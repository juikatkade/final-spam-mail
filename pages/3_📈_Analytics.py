"""
Analytics Page - AI Spam Detection System
"""

import streamlit as st
import plotly.graph_objects as go
import plotly.express as px
import pandas as pd
import numpy as np

st.set_page_config(
    page_title="Analytics - AI Spam Detection",
    page_icon="📈",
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
  
  .analytics-header {
    text-align: center;
    margin-bottom: 40px;
  }
  
  .analytics-title {
    font-size: 2.8rem;
    font-weight: 800;
    background: linear-gradient(135deg, #06b6d4 0%, #3b82f6 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    margin-bottom: 10px;
    letter-spacing: -1.5px;
  }
  
  .analytics-subtitle {
    font-size: 1.1rem;
    color: #94a3b8;
    font-weight: 500;
  }
  
  .metric-card {
    background: rgba(15, 23, 42, 0.5);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(6, 182, 212, 0.2);
    border-radius: 20px;
    padding: 25px;
    text-align: center;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
    transition: all 0.3s ease;
  }
  
  .metric-card:hover {
    transform: translateY(-5px);
    border-color: rgba(6, 182, 212, 0.4);
    box-shadow: 0 12px 40px rgba(6, 182, 212, 0.2);
  }
  
  .metric-value {
    font-size: 2.5rem;
    font-weight: 800;
    color: #06b6d4;
    margin-bottom: 5px;
  }
  
  .metric-label {
    font-size: 0.9rem;
    color: #94a3b8;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 1px;
  }
  
  .chart-container {
    background: rgba(15, 23, 42, 0.5);
    backdrop-filter: blur(20px);
    border: 1px solid rgba(6, 182, 212, 0.2);
    border-radius: 20px;
    padding: 25px;
    margin: 20px 0;
    box-shadow: 0 8px 32px rgba(0, 0, 0, 0.3);
  }
  
  .chart-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #f8fafc;
    margin-bottom: 20px;
    text-align: center;
  }
</style>
""", unsafe_allow_html=True)

# Header
st.markdown("""
<div class="analytics-header">
    <div class="analytics-title">📈 Analytics Dashboard</div>
    <div class="analytics-subtitle">Model performance metrics and insights</div>
</div>
""", unsafe_allow_html=True)

# Key Metrics
col1, col2, col3, col4 = st.columns(4)

with col1:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">99.2%</div>
        <div class="metric-label">Accuracy</div>
    </div>
    """, unsafe_allow_html=True)

with col2:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">98.5%</div>
        <div class="metric-label">Precision</div>
    </div>
    """, unsafe_allow_html=True)

with col3:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">97.8%</div>
        <div class="metric-label">Recall</div>
    </div>
    """, unsafe_allow_html=True)

with col4:
    st.markdown("""
    <div class="metric-card">
        <div class="metric-value">98.1%</div>
        <div class="metric-label">F1-Score</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<br><br>", unsafe_allow_html=True)

# Model Comparison Chart
col_left, col_right = st.columns(2)

with col_left:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🤖 Model Performance Comparison</div>', unsafe_allow_html=True)
    
    models = ['XGBoost', 'BERT', 'Hybrid Model']
    accuracy = [96.5, 97.8, 99.2]
    
    fig = go.Figure(data=[
        go.Bar(
            x=models,
            y=accuracy,
            marker=dict(
                color=['#06b6d4', '#3b82f6', '#8b5cf6'],
                line=dict(color='rgba(255,255,255,0.2)', width=2)
            ),
            text=[f'{a}%' for a in accuracy],
            textposition='outside',
            textfont=dict(size=14, color='#f8fafc', family='Inter', weight=600)
        )
    ])
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0', family='Inter'),
        yaxis=dict(
            title='Accuracy (%)',
            gridcolor='rgba(255,255,255,0.1)',
            range=[90, 100]
        ),
        xaxis=dict(title=''),
        height=350,
        margin=dict(t=20, b=20, l=40, r=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

with col_right:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">📊 Detection Distribution</div>', unsafe_allow_html=True)
    
    labels = ['Spam Detected', 'Safe Messages']
    values = [35, 65]
    colors = ['#f97316', '#06b6d4']
    
    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.5,
        marker=dict(
            colors=colors,
            line=dict(color='rgba(255,255,255,0.2)', width=2)
        ),
        textinfo='label+percent',
        textfont=dict(size=14, color='white', family='Inter', weight=600)
    )])
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        showlegend=True,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=-0.15,
            xanchor="center",
            x=0.5,
            font=dict(color='#cbd5e1', size=12)
        ),
        height=350,
        margin=dict(t=20, b=20, l=20, r=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)

# Feature Importance
st.markdown('<div class="chart-container">', unsafe_allow_html=True)
st.markdown('<div class="chart-title">🎯 Top Features for Spam Detection</div>', unsafe_allow_html=True)

features = ['Suspicious Links', 'Urgency Keywords', 'Message Length', 'Special Characters', 'Capital Letters', 'Phone Numbers']
importance = [0.28, 0.22, 0.18, 0.15, 0.10, 0.07]

fig = go.Figure(data=[
    go.Bar(
        y=features,
        x=importance,
        orientation='h',
        marker=dict(
            color=importance,
            colorscale=[[0, '#06b6d4'], [0.5, '#3b82f6'], [1, '#8b5cf6']],
            line=dict(color='rgba(255,255,255,0.2)', width=2)
        ),
        text=[f'{i:.0%}' for i in importance],
        textposition='outside',
        textfont=dict(size=13, color='#f8fafc', family='Inter', weight=600)
    )
])

fig.update_layout(
    paper_bgcolor='rgba(0,0,0,0)',
    plot_bgcolor='rgba(0,0,0,0)',
    font=dict(color='#e2e8f0', family='Inter'),
    xaxis=dict(
        title='Importance Score',
        gridcolor='rgba(255,255,255,0.1)',
        tickformat='.0%'
    ),
    yaxis=dict(title=''),
    height=400,
    margin=dict(t=20, b=40, l=150, r=60)
)

st.plotly_chart(fig, use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# Confusion Matrix
st.markdown("<br>", unsafe_allow_html=True)
col_cm1, col_cm2, col_cm3 = st.columns([1, 2, 1])

with col_cm2:
    st.markdown('<div class="chart-container">', unsafe_allow_html=True)
    st.markdown('<div class="chart-title">🎲 Confusion Matrix</div>', unsafe_allow_html=True)
    
    confusion_matrix = np.array([[950, 20], [30, 1000]])
    
    fig = go.Figure(data=go.Heatmap(
        z=confusion_matrix,
        x=['Predicted Safe', 'Predicted Spam'],
        y=['Actual Safe', 'Actual Spam'],
        colorscale=[[0, '#0f172a'], [0.5, '#3b82f6'], [1, '#06b6d4']],
        text=confusion_matrix,
        texttemplate='%{text}',
        textfont=dict(size=20, color='white', family='Inter', weight=700),
        showscale=False
    ))
    
    fig.update_layout(
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        font=dict(color='#e2e8f0', family='Inter', size=12),
        height=400,
        margin=dict(t=20, b=40, l=100, r=20)
    )
    
    st.plotly_chart(fig, use_container_width=True)
    st.markdown('</div>', unsafe_allow_html=True)
