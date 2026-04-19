"""
Detector Page - AI Spam Detection System
"""

import os
import pickle
import numpy as np
import streamlit as st
import plotly.graph_objects as go

import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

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

# Page Config
st.set_page_config(
    page_title="Spam Detector",
    page_icon="🔍",
    layout="centered"
)

# Custom CSS
st.markdown("""
<style>
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }
  
  .stApp {
    background: linear-gradient(135deg, #0f172a 0%, #1e293b 50%, #334155 100%);
    color: #e2e8f0;
  }
  
  .detector-header {
    text-align: center;
    margin-bottom: 40px;
  }
  
  .detector-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
    letter-spacing: -1.5px;
  }
  
  .detector-subtitle {
    font-size: 1.1rem;
    color: #94a3b8;
    font-weight: 500;
  }
  
  .glass-card {
    background: rgba(15, 23, 42, 0.5);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(6, 182, 212, 0.2);
    border-radius: 24px;
    padding: 35px;
    box-shadow: 0 12px 40px rgba(0, 0, 0, 0.4), inset 0 1px 0 rgba(255, 255, 255, 0.1);
    margin-bottom: 30px;
  }
  
  .stTextArea textarea {
    background: rgba(2, 6, 23, 0.6) !important;
    border: 2px solid rgba(6, 182, 212, 0.3) !important;
    color: #f8fafc !important;
    border-radius: 16px;
    font-size: 16px;
    padding: 1.2rem;
    box-shadow: inset 0 2px 4px rgba(0,0,0,0.3);
    transition: all 0.3s ease;
  }
  
  .stTextArea textarea:focus {
    border-color: #06b6d4 !important;
    box-shadow: 0 0 20px rgba(6, 182, 212, 0.4), inset 0 2px 4px rgba(0,0,0,0.3) !important;
    outline: none !important;
  }
  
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
    box-shadow: 0 12px 35px rgba(6, 182, 212, 0.6);
  }
  
  .result-card-spam {
    background: linear-gradient(135deg, rgba(249, 115, 22, 0.15) 0%, rgba(234, 88, 12, 0.25) 100%);
    border: 2px solid rgba(249, 115, 22, 0.5);
    border-radius: 24px;
    padding: 40px 24px;
    text-align: center;
    box-shadow: 0 15px 50px rgba(249, 115, 22, 0.3);
    animation: slideUpFade 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
  }
  
  .result-card-safe {
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.15) 0%, rgba(8, 145, 178, 0.25) 100%);
    border: 2px solid rgba(6, 182, 212, 0.5);
    border-radius: 24px;
    padding: 40px 24px;
    text-align: center;
    box-shadow: 0 15px 50px rgba(6, 182, 212, 0.3);
    animation: slideUpFade 0.6s cubic-bezier(0.16, 1, 0.3, 1) forwards;
  }

  .title-icon { 
    font-size: 3.5rem; 
    margin-bottom: 0.5rem; 
    filter: drop-shadow(0 4px 8px rgba(0,0,0,0.4)); 
  }
  
  .result-title { 
    font-size: 2rem; 
    font-weight: 800; 
    margin-bottom: 0.5rem; 
    letter-spacing: -0.5px; 
  }
  
  .confidence-text { 
    font-size: 4.5rem; 
    font-weight: 800; 
    letter-spacing: -2px; 
    margin: 0.5rem 0; 
    line-height: 1; 
  }
  
  .safe-text { 
    color: #06b6d4; 
    text-shadow: 0 2px 15px rgba(6, 182, 212, 0.5); 
  }
  
  .spam-text { 
    color: #f97316; 
    text-shadow: 0 2px 15px rgba(249, 115, 22, 0.5); 
  }

  @keyframes slideUpFade {
    from { opacity: 0; transform: translateY(30px); }
    to { opacity: 1; transform: translateY(0); }
  }
</style>
""", unsafe_allow_html=True)

# Load Models
@st.cache_resource(show_spinner="🤖 Initializing AI Engine...")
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
    enc = tokenizer([text], padding=True, truncation=True, max_length=64, return_tensors='pt')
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

def create_pie_chart(spam_prob):
    """Create a dynamic pie chart showing spam vs not spam probability"""
    not_spam_prob = 1 - spam_prob
    
    spam_color = '#f97316'
    safe_color = '#06b6d4'
    
    fig = go.Figure(data=[go.Pie(
        labels=['Spam Risk', 'Safe'],
        values=[spam_prob, not_spam_prob],
        hole=0.5,
        marker=dict(
            colors=[spam_color, safe_color],
            line=dict(color='rgba(255,255,255,0.15)', width=3)
        ),
        textinfo='label+percent',
        textfont=dict(size=15, color='white', family='Inter', weight=600),
        hovertemplate='<b>%{label}</b><br>Probability: %{value:.1%}<extra></extra>',
        pull=[0.05, 0]
    )])
    
    fig.update_layout(
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.2,
            xanchor="center",
            x=0.5,
            font=dict(color='#cbd5e1', size=13, family='Inter')
        ),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin=dict(t=30, b=30, l=20, r=20),
        height=320,
        annotations=[dict(
            text=f'<b>{spam_prob:.1%}</b><br><span style="font-size:12px; color:#94a3b8;">Spam Score</span>',
            x=0.5, y=0.5,
            font=dict(size=26, color='#f8fafc', family='Inter'),
            showarrow=False
        )]
    )
    
    return fig

def create_circular_meter(confidence_score):
    """Create a circular progress meter with color-coded risk levels"""
    if confidence_score >= 0.7:
        color = '#f97316'
        risk_label = 'HIGH RISK'
    elif confidence_score >= 0.4:
        color = '#fbbf24'
        risk_label = 'MODERATE'
    else:
        color = '#06b6d4'
        risk_label = 'SAFE'
    
    percentage = confidence_score * 100
    
    fig = go.Figure()
    
    fig.add_trace(go.Indicator(
        mode="gauge+number",
        value=percentage,
        domain={'x': [0, 1], 'y': [0, 1]},
        number={
            'suffix': "%",
            'font': {'size': 52, 'color': '#f8fafc', 'family': 'Inter', 'weight': 700}
        },
        gauge={
            'axis': {
                'range': [None, 100], 
                'tickwidth': 2, 
                'tickcolor': "rgba(255,255,255,0.15)",
                'tickfont': {'size': 11, 'color': '#94a3b8'}
            },
            'bar': {'color': color, 'thickness': 0.8},
            'bgcolor': "rgba(15, 23, 42, 0.6)",
            'borderwidth': 3,
            'bordercolor': "rgba(255,255,255,0.1)",
            'steps': [
                {'range': [0, 40], 'color': 'rgba(6, 182, 212, 0.12)'},
                {'range': [40, 70], 'color': 'rgba(251, 191, 36, 0.12)'},
                {'range': [70, 100], 'color': 'rgba(249, 115, 22, 0.12)'}
            ],
            'threshold': {
                'line': {'color': color, 'width': 5},
                'thickness': 0.85,
                'value': percentage
            }
        }
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font={'color': '#e2e8f0', 'family': 'Inter'},
        height=320,
        margin=dict(t=40, b=50, l=20, r=20),
        annotations=[
            dict(
                text=f'<b>{risk_label}</b>',
                x=0.5, y=0.12,
                font=dict(size=15, color=color, family='Inter', weight=700),
                showarrow=False
            )
        ]
    )
    
    return fig

# Header
st.markdown("""
<div class="detector-header">
    <div class="detector-title">🔍 Spam Detector</div>
    <div class="detector-subtitle">Analyze messages with AI-powered detection</div>
</div>
""", unsafe_allow_html=True)

# Load models
tfidf, xgb, meta_clf, tokenizer, bert = load_models()

# Input Section
st.markdown('<div class="glass-card">', unsafe_allow_html=True)
message = st.text_area(
    "Message content", 
    placeholder="Paste your message here for analysis...", 
    height=140, 
    label_visibility="collapsed"
)

col1, col2, col3 = st.columns([1, 2, 1])
with col2:
    scan_clicked = st.button("🚀 Scan Message")
st.markdown('</div>', unsafe_allow_html=True)

# Processing
if scan_clicked:
    if not message.strip():
        st.warning("⚠️ Please enter a message to scan.")
    else:
        if xgb is None or tfidf is None:
            st.error("❌ Error: ML Models not found. Please ensure model files exist.")
        else:
            with st.spinner("🔄 Analyzing message..."):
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
                
                # Apply heuristics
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
                
                # Explanations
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

                # Result Card
                if is_spam:
                    spam_html = f"""
                    <div class="result-card-spam">
                        <div class="title-icon">🚨</div>
                        <div class="result-title spam-text">Spam Detected</div>
                        <div class="confidence-text spam-text">{final_score:.1%}</div>
                        <div style="color: #cbd5e1; font-weight: 600; letter-spacing: 2px; text-transform: uppercase; font-size: 0.85rem;">Confidence Score</div>
                    </div>
                    """
                    st.markdown(spam_html, unsafe_allow_html=True)
                else:
                    safe_html = f"""
                    <div class="result-card-safe">
                        <div class="title-icon">✅</div>
                        <div class="result-title safe-text">Safe Message</div>
                        <div class="confidence-text safe-text">{final_score:.1%}</div>
                        <div style="color: #cbd5e1; font-weight: 600; letter-spacing: 2px; text-transform: uppercase; font-size: 0.85rem;">Confidence Score</div>
                    </div>
                    """
                    st.markdown(safe_html, unsafe_allow_html=True)
                
                # Visualizations
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("""
                <div style='text-align: center; margin: 30px 0 20px 0;'>
                    <div style='font-size: 1.4rem; font-weight: 700; color: #f8fafc; margin-bottom: 8px; letter-spacing: -0.5px;'>
                        📊 Analysis Dashboard
                    </div>
                    <div style='font-size: 0.95rem; color: #94a3b8; font-weight: 500;'>
                        Real-time probability metrics and risk assessment
                    </div>
                </div>
                """, unsafe_allow_html=True)
                
                viz_col1, viz_col2 = st.columns(2, gap="medium")
                
                with viz_col1:
                    st.markdown("""
                    <div style='background: rgba(15, 23, 42, 0.4); 
                                backdrop-filter: blur(12px); 
                                border: 1px solid rgba(6, 182, 212, 0.2); 
                                border-radius: 20px; 
                                padding: 20px 16px 16px 16px;
                                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);'>
                        <div style='text-align: center; color: #cbd5e1; font-weight: 600; font-size: 0.95rem; margin-bottom: 12px; letter-spacing: 0.5px;'>
                            📊 PROBABILITY SPLIT
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    pie_chart = create_pie_chart(final_score)
                    st.plotly_chart(pie_chart, use_container_width=True, key=f"pie_{final_score}_{hash(message)}")
                
                with viz_col2:
                    st.markdown("""
                    <div style='background: rgba(15, 23, 42, 0.4); 
                                backdrop-filter: blur(12px); 
                                border: 1px solid rgba(6, 182, 212, 0.2); 
                                border-radius: 20px; 
                                padding: 20px 16px 16px 16px;
                                box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);'>
                        <div style='text-align: center; color: #cbd5e1; font-weight: 600; font-size: 0.95rem; margin-bottom: 12px; letter-spacing: 0.5px;'>
                            🎯 CONFIDENCE METER
                        </div>
                    </div>
                    """, unsafe_allow_html=True)
                    meter_chart = create_circular_meter(final_score)
                    st.plotly_chart(meter_chart, use_container_width=True, key=f"meter_{final_score}_{hash(message)}")
                
                # Insights
                st.markdown("<br>", unsafe_allow_html=True)
                st.markdown("""
                <div style='font-size: 1.2rem; font-weight: 700; color: #f8fafc; margin: 25px 0 15px 0; letter-spacing: -0.3px;'>
                    💡 Detection Insights
                </div>
                """, unsafe_allow_html=True)
                for icon, text in explanations:
                    st.markdown(f"""
                    <div style='background: rgba(15, 23, 42, 0.3); 
                                border-left: 3px solid #06b6d4; 
                                padding: 12px 18px; 
                                margin-bottom: 10px; 
                                border-radius: 8px;
                                font-size: 0.95rem;
                                color: #e2e8f0;'>
                        {icon} <strong>{text}</strong>
                    </div>
                    """, unsafe_allow_html=True)
