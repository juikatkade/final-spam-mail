# 🛡️ AI Spam Detection System

A professional multi-page web application for detecting spam messages using advanced machine learning and natural language processing techniques.

![Python](https://img.shields.io/badge/Python-3.9+-blue.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-1.32+-red.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## 🌟 Features

### 🤖 Hybrid AI Engine
- **XGBoost**: Gradient boosting for robust classification
- **BERT**: Transformer-based deep learning model
- **Custom Heuristics**: Rule-based spam detection
- **Meta-Learning**: Ensemble approach combining all models

### 📊 Interactive Visualizations
- **Pie Chart**: Real-time probability distribution (Spam vs Safe)
- **Circular Gauge**: Confidence meter with color-coded risk levels
- **Analytics Dashboard**: Model performance metrics and insights

### 🎨 Professional Multi-Page UI
- **Home Page**: Feature showcase and statistics
- **Detector Page**: Main spam detection interface
- **Analytics Page**: Performance metrics and visualizations

### 🔒 Privacy-Focused
- All processing happens locally
- No data sent to external servers
- Your messages stay private

## 🚀 Quick Start

### Prerequisites
- Python 3.9 or higher
- pip package manager

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/juikatkade/final-spam-mail.git
cd final-spam-mail
```

2. **Install dependencies**
```bash
pip install -r requirements.txt
```

3. **Run the application**
```bash
streamlit run app.py
```

4. **Open in browser**
Navigate to `http://localhost:8501`

## 📱 Pages Overview

### 🏠 Home Page
- Hero section with gradient design
- Key statistics (99.2% accuracy, <100ms response time)
- Feature cards showcasing capabilities
- Call-to-action button

### 🔍 Detector Page
- Message input with glass-morphism design
- Real-time spam detection
- Confidence score display
- Interactive visualizations:
  - Probability split pie chart
  - Confidence meter gauge
- Detection insights and explanations

### 📈 Analytics Page
- Model performance metrics
- Comparison charts (XGBoost, BERT, Hybrid)
- Detection distribution
- Feature importance visualization
- Confusion matrix heatmap

## 🎨 Design Features

- **Color Scheme**: Cyan → Blue → Purple gradients
- **Glass-morphism**: Modern backdrop blur effects
- **Responsive Layout**: Works on all screen sizes
- **Smooth Animations**: Hover effects and transitions
- **Professional Typography**: Inter font family

## 🛠️ Technology Stack

- **Frontend**: Streamlit
- **Visualization**: Plotly
- **ML Models**: XGBoost, Transformers (BERT)
- **NLP**: scikit-learn, TF-IDF
- **Data Processing**: NumPy, Pandas

## 📊 Model Performance

| Metric | Score |
|--------|-------|
| Accuracy | 99.2% |
| Precision | 98.5% |
| Recall | 97.8% |
| F1-Score | 98.1% |

## 🔧 Project Structure

```
final-spam-mail/
├── app.py                      # Main landing page
├── pages/
│   ├── 1_🏠_Home.py           # Home page
│   ├── 2_🔍_Detector.py       # Spam detection page
│   └── 3_📈_Analytics.py      # Analytics dashboard
├── preprocessing.py            # Text preprocessing
├── features.py                 # Feature extraction
├── model.py                    # Model training
├── evaluate.py                 # Model evaluation
├── requirements.txt            # Dependencies
├── spam.csv                    # Dataset
├── tfidf_vectorizer.pkl       # TF-IDF vectorizer
├── xgb_model.pkl              # XGBoost model
└── README.md                   # Documentation
```

## 🎯 How It Works

1. **Input**: User enters a message
2. **Preprocessing**: Text cleaning and normalization
3. **Feature Extraction**: TF-IDF + handcrafted features
4. **Model Prediction**: Hybrid AI engine processes the message
5. **Heuristics**: Custom rules for enhanced accuracy
6. **Output**: Spam/Safe classification with confidence score
7. **Visualization**: Interactive charts and insights

## 📝 Usage Example

```python
# Example message
message = "Congratulations! You've won a free iPhone. Click here to claim now!"

# The system will:
# 1. Detect spam keywords ("free", "won", "click here")
# 2. Analyze text patterns
# 3. Calculate confidence score
# 4. Display result with visualizations
```

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add some AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 👤 Author

**Jui Katkade**
- GitHub: [@juikatkade](https://github.com/juikatkade)

## 🙏 Acknowledgments

- Dataset: SMS Spam Collection Dataset
- Models: XGBoost, DistilBERT
- Framework: Streamlit
- Visualization: Plotly

## 📞 Support

If you have any questions or issues, please open an issue on GitHub.

---

⭐ Star this repository if you find it helpful!
