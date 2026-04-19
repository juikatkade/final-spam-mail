"""
Home Page - AI Spam Detection System
"""

import streamlit as st

st.set_page_config(
    page_title="Home - AI Spam Detection",
    page_icon="🏠",
    layout="wide"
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
  
  .hero-section {
    text-align: center;
    padding: 60px 20px;
    background: linear-gradient(135deg, rgba(6, 182, 212, 0.1) 0%, rgba(59, 130, 246, 0.1) 100%);
    border-radius: 24px;
    margin: 40px auto;
    max-width: 900px;
    border: 1px solid rgba(6, 182, 212, 0.2);
    box-shadow: 0 20px 60px rgba(0, 0, 0, 0.4);
  }
  
  .hero-title {
    font-size: 3.5rem;
    font-weight: 800;
    background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 50%, #8b5cf6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 20px;
    letter-spacing: -2px;
  }
  
  .hero-subtitle {
    font-size: 1.3rem;
    color: #94a3b8;
    font-weight: 500;
    margin-bottom: 30px;
    line-height: 1.6;
  }
  
  .feature-card {
    background: rgba(15, 23, 42, 0.6);
    backdrop-filter: blur(16px);
    border: 1px solid rgba(255, 255, 255, 0.1);
    border-radius: 20px;
    padding: 30px;
    margin: 20px 0;
    transition: all 0.3s ease;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
  }
  
  .feature-card:hover {
    transform: translateY(-5px);
    border-color: rgba(6, 182, 212, 0.4);
    box-shadow: 0 12px 40px rgba(6, 182, 212, 0.2);
  }
  
  .feature-icon {
    font-size: 3rem;
    margin-bottom: 15px;
  }
  
  .feature-title {
    font-size: 1.5rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 10px;
  }
  
  .feature-desc {
    font-size: 1rem;
    color: #cbd5e1;
    line-height: 1.6;
  }
  
  .stats-container {
    display: flex;
    justify-content: space-around;
    margin: 40px 0;
    flex-wrap: wrap;
  }
  
  .stat-box {
    text-align: center;
    padding: 25px;
    background: rgba(6, 182, 212, 0.1);
    border-radius: 16px;
    border: 1px solid rgba(6, 182, 212, 0.3);
    min-width: 200px;
    margin: 10px;
  }
  
  .stat-number {
    font-size: 2.5rem;
    font-weight: 800;
    color: #06b6d4;
    margin-bottom: 5px;
  }
  
  .stat-label {
    font-size: 0.95rem;
    color: #94a3b8;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
  }
  
  .cta-button {
    display: inline-block;
    padding: 16px 40px;
    background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%);
    color: white;
    font-weight: 700;
    font-size: 1.1rem;
    border-radius: 12px;
    text-decoration: none;
    transition: all 0.3s ease;
    box-shadow: 0 8px 25px rgba(6, 182, 212, 0.4);
    border: none;
    cursor: pointer;
  }
  
  .cta-button:hover {
    transform: translateY(-3px);
    box-shadow: 0 12px 35px rgba(6, 182, 212, 0.6);
  }
</style>
""", unsafe_allow_html=True)

# Hero Section
st.markdown("""
<div class="hero-section">
    <div class="hero-title">🛡️ AI Spam Detection</div>
    <div class="hero-subtitle">
        Advanced machine learning powered spam detection system<br>
        Protect yourself from malicious messages with cutting-edge AI technology
    </div>
</div>
""", unsafe_allow_html=True)

# Stats Section
st.markdown("""
<div class="stats-container">
    <div class="stat-box">
        <div class="stat-number">99.2%</div>
        <div class="stat-label">Accuracy</div>
    </div>
    <div class="stat-box">
        <div class="stat-number">&lt;100ms</div>
        <div class="stat-label">Response Time</div>
    </div>
    <div class="stat-box">
        <div class="stat-number">3</div>
        <div class="stat-label">AI Models</div>
    </div>
</div>
""", unsafe_allow_html=True)

# Features Section
st.markdown("<br><br>", unsafe_allow_html=True)

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🤖</div>
        <div class="feature-title">Hybrid AI Engine</div>
        <div class="feature-desc">
            Combines XGBoost, BERT, and custom heuristics for maximum accuracy
        </div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">⚡</div>
        <div class="feature-title">Real-Time Analysis</div>
        <div class="feature-desc">
            Instant spam detection with detailed probability metrics and insights
        </div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">📊</div>
        <div class="feature-title">Visual Analytics</div>
        <div class="feature-desc">
            Interactive charts and gauges for comprehensive risk assessment
        </div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

col4, col5, col6 = st.columns(3)

with col4:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🔒</div>
        <div class="feature-title">Privacy First</div>
        <div class="feature-desc">
            All processing happens locally - your messages stay private
        </div>
    </div>
    """, unsafe_allow_html=True)

with col5:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">🎯</div>
        <div class="feature-title">Smart Detection</div>
        <div class="feature-desc">
            Advanced pattern recognition with custom keyword analysis
        </div>
    </div>
    """, unsafe_allow_html=True)

with col6:
    st.markdown("""
    <div class="feature-card">
        <div class="feature-icon">💡</div>
        <div class="feature-title">Explainable AI</div>
        <div class="feature-desc">
            Understand why messages are flagged with detailed insights
        </div>
    </div>
    """, unsafe_allow_html=True)

# CTA Section
st.markdown("<br><br>", unsafe_allow_html=True)
st.markdown("""
<div style="text-align: center; padding: 40px 20px;">
    <div style="font-size: 2rem; font-weight: 700; color: #f8fafc; margin-bottom: 20px;">
        Ready to detect spam?
    </div>
    <div style="font-size: 1.1rem; color: #94a3b8; margin-bottom: 30px;">
        Try our AI-powered spam detector now
    </div>
</div>
""", unsafe_allow_html=True)

col_left, col_center, col_right = st.columns([1, 1, 1])
with col_center:
    if st.button("🚀 Start Scanning", use_container_width=True, type="primary"):
        st.switch_page("pages/2_🔍_Detector.py")
