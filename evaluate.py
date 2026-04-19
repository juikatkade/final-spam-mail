"""
evaluate.py
-----------
Comprehensive evaluation of the SMS Spam Detector models.
Outputs Accuracy, Precision, Recall, F1-Score, and Confusion Matrix.
"""

import os
import pickle
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score

from preprocessing import preprocess
from features import extract_handcrafted, build_feature_matrix
from model import DATA_PATH, load_data

try:
    import torch
    import scipy
    from transformers import AutoTokenizer, AutoModelForSequenceClassification
    TRANSFORMERS_AVAILABLE = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError:
    TRANSFORMERS_AVAILABLE = False
    DEVICE = "cpu"

def evaluate_models():
    print("--- Starting Comprehensive Evaluation ---")
    
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    print("Loading test data...")
    df = load_data(DATA_PATH)
    
    # We will evaluate on a small random sample of the dataset just for reporting
    df_eval = df.sample(n=min(500, len(df)), random_state=99)
    raw_msgs = df_eval['message'].tolist()
    labels = df_eval['label'].values
    cleaned = preprocess(raw_msgs)

    # 1. Load objects
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('xgb_model.pkl', 'rb') as f:
            xgb = pickle.load(f)
    except Exception as e:
        print(f"Error loading base models: {e}")
        return

    meta_clf, tokenizer, bert = None, None, None
    if TRANSFORMERS_AVAILABLE and os.path.exists('meta_model.pkl'):
        try:
            with open('meta_model.pkl', 'rb') as f:
                meta_clf = pickle.load(f)
            tokenizer = AutoTokenizer.from_pretrained('distilbert_local')
            bert = AutoModelForSequenceClassification.from_pretrained('distilbert_local').to(DEVICE)
            bert.eval()
        except Exception as e:
            print(f"Meta-classifier or BERT failed to load: {e}")

    # 2. Extract features & XGBoost probabilities
    X_tfidf = tfidf.transform(cleaned)
    hc = extract_handcrafted(raw_msgs)
    X_xgb = build_feature_matrix(X_tfidf, hc)
    prob_xgb = xgb.predict_proba(X_xgb)[:, 1]

    # 3. Extract DistilBERT probabilities
    prob_bert = None
    if bert and tokenizer:
        print("Extracting DistilBERT predictions...")
        # Process in batches for safety
        import numpy as np
        all_probs = []
        batch_size = 32
        for i in range(0, len(raw_msgs), batch_size):
            batch = raw_msgs[i: i+batch_size]
            enc = tokenizer(batch, padding=True, truncation=True, max_length=64, return_tensors='pt')
            enc = {k: v.to(DEVICE) for k, v in enc.items()}
            with torch.no_grad():
                out = bert(**enc)
            probs = scipy.special.softmax(out.logits.cpu().numpy(), axis=1)[:, 1]
            all_probs.extend(probs)
        prob_bert = np.array(all_probs)

    # 4. Fusion
    final_probs = prob_xgb
    model_name = "XGBoost-Only"
    if meta_clf and prob_bert is not None:
        import numpy as np
        X_meta = np.column_stack((prob_xgb, prob_bert))
        final_probs = meta_clf.predict_proba(X_meta)[:, 1]
        model_name = "Hybrid (XGBoost + DistilBERT Stacking)"

    # Default threshold 0.6
    THRESHOLD = 0.6
    preds = (final_probs >= THRESHOLD).astype(int)

    # 5. Metrics
    print(f"\nEvaluating Model: {model_name} (Threshold {THRESHOLD})")
    print(f"Samples evaluated: {len(labels)}")
    print("--------------------------------------------------")
    
    acc = accuracy_score(labels, preds)
    print(f"Accuracy: {acc:.4f}\n")
    
    print("Classification Report:")
    print(classification_report(labels, preds, target_names=["Ham", "Spam"]))
    
    print("Confusion Matrix:")
    cm = confusion_matrix(labels, preds)
    print(f"         Predicted Ham   Predicted Spam")
    print(f"True Ham      {cm[0,0]:<14} {cm[0,1]}")
    print(f"True Spam     {cm[1,0]:<14} {cm[1,1]}\n")

if __name__ == "__main__":
    evaluate_models()
