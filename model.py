"""
model.py
--------
Trains and saves the hybrid SMS spam detection system.
- Fine-tunes DistilBERT for sequence classification.
- Extracts predictions from XGBoost and DistilBERT.
- Trains a Meta-Classifier (Logistic Regression) to fuse both probabilities.
"""

import os
import pickle
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from preprocessing import preprocess
from features import extract_handcrafted, build_feature_matrix

DATA_PATH = "spam.csv"
BERT_MODEL_NAME = "distilbert-base-uncased"
MAX_LEN = 64

# Attempt to load transformer libraries
try:
    import torch
    from transformers import (
        AutoTokenizer, 
        AutoModelForSequenceClassification, 
        Trainer, 
        TrainingArguments
    )
    from torch.utils.data import Dataset
    import scipy
    TRANSFORMERS_AVAILABLE = True
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
except ImportError as e:
    print(f"Transformers or PyTorch not available: {e}")
    TRANSFORMERS_AVAILABLE = False
    DEVICE = "cpu"

if TRANSFORMERS_AVAILABLE:
    class SMSDataset(Dataset):
        def __init__(self, encodings, labels):
            self.encodings = encodings
            self.labels = labels

        def __getitem__(self, idx):
            item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
            item['labels'] = torch.tensor(self.labels[idx], dtype=torch.long)
            return item

        def __len__(self):
            return len(self.labels)
else:
    class SMSDataset:
        pass

def load_data(path: str):
    df = pd.read_csv(path, encoding='latin-1')[['v1', 'v2']]
    df.columns = ['label', 'message']
    df['label'] = (df['label'] == 'spam').astype(int)
    return df

def train():
    if not os.path.exists(DATA_PATH):
        print(f"Error: {DATA_PATH} not found.")
        return

    print("Loading data...")
    df = load_data(DATA_PATH)

    raw_msgs = df['message'].tolist()
    cleaned = preprocess(raw_msgs)
    labels = df['label'].values

    # Train/Val split
    (raw_train, raw_val,
     clean_train, clean_val,
     y_train, y_val) = train_test_split(
        raw_msgs, cleaned, labels,
        test_size=0.2, random_state=42, stratify=labels
    )
    
    # We further split train to train/meta_train to avoid overfitting the meta classifier safely
    # For simplicity & lightweight processing, we'll use a standard K-fold or simply train meta-classifier on validation set
    (raw_t_sub, raw_m_sub,
     clean_t_sub, clean_m_sub,
     y_t_sub, y_m_sub) = train_test_split(
        raw_train, clean_train, y_train,
        test_size=0.25, random_state=42, stratify=y_train
    )

    print("=== Training Base Model 1: XGBoost ===")
    tfidf = TfidfVectorizer(max_features=5000, ngram_range=(1, 2))
    X_tfidf_train = tfidf.fit_transform(clean_t_sub)
    X_tfidf_meta = tfidf.transform(clean_m_sub)
    X_tfidf_val = tfidf.transform(clean_val)

    hc_train = extract_handcrafted(raw_t_sub)
    hc_meta = extract_handcrafted(raw_m_sub)
    hc_val = extract_handcrafted(raw_val)

    X_train_xgb = build_feature_matrix(X_tfidf_train, hc_train)
    X_meta_xgb = build_feature_matrix(X_tfidf_meta, hc_meta)
    X_val_xgb = build_feature_matrix(X_tfidf_val, hc_val)

    sample_weights_xgb = compute_sample_weight('balanced', y_t_sub)

    xgb = XGBClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1,
        eval_metric='logloss', random_state=42, n_jobs=-1
    )
    xgb.fit(X_train_xgb, y_t_sub, sample_weight=sample_weights_xgb)
    
    prob_xgb_meta = xgb.predict_proba(X_meta_xgb)[:, 1]
    prob_xgb_val = xgb.predict_proba(X_val_xgb)[:, 1]

    meta_clf = None

    prob_bert_meta = None
    prob_bert_val = None

    if TRANSFORMERS_AVAILABLE:
        try:
            print("\n=== Training Base Model 2: DistilBERT ===")
            tokenizer = AutoTokenizer.from_pretrained(BERT_MODEL_NAME)
            
            # Prepare datasets
            enc_t_sub = tokenizer(raw_t_sub, padding=True, truncation=True, max_length=MAX_LEN)
            enc_m_sub = tokenizer(raw_m_sub, padding=True, truncation=True, max_length=MAX_LEN)
            enc_val = tokenizer(raw_val, padding=True, truncation=True, max_length=MAX_LEN)
            
            dataset_t_sub = SMSDataset(enc_t_sub, y_t_sub)
            dataset_m_sub = SMSDataset(enc_m_sub, y_m_sub)
            dataset_val = SMSDataset(enc_val, y_val)

            model_bert = AutoModelForSequenceClassification.from_pretrained(BERT_MODEL_NAME, num_labels=2).to(DEVICE)

            # Keep training very lightweight to prevent system hang (no GPU)
            training_args = TrainingArguments(
                output_dir='./results',
                num_train_epochs=1,            # strictly 1 epoch
                max_steps=50,                  # limit steps heavily for CPU usability
                per_device_train_batch_size=8,
                per_device_eval_batch_size=8,
                logging_dir='./logs',
                logging_steps=10,
                eval_strategy="no",
                save_strategy="no",
                use_cpu=True # Force CPU as per previous check
            )

            trainer = Trainer(
                model=model_bert,
                args=training_args,
                train_dataset=dataset_t_sub,
            )
            
            print("Fine-tuning DistilBERT (Fast Mode)...")
            trainer.train()

            print("Extracting probabilities...")
            pred_m_sub = trainer.predict(dataset_m_sub)
            prob_bert_meta = scipy.special.softmax(pred_m_sub.predictions, axis=1)[:, 1]

            pred_val = trainer.predict(dataset_val)
            prob_bert_val = scipy.special.softmax(pred_val.predictions, axis=1)[:, 1]

            print("\n=== Training Meta-Classifier (Fusion) ===")
            # Stack features: [XGB_prob, BERT_prob]
            X_meta = np.column_stack((prob_xgb_meta, prob_bert_meta))
            meta_clf = LogisticRegression(class_weight='balanced')
            meta_clf.fit(X_meta, y_m_sub)

            X_val_meta = np.column_stack((prob_xgb_val, prob_bert_val))
            final_preds = (meta_clf.predict_proba(X_val_meta)[:, 1] >= 0.6).astype(int)

            print("\n=== Hybrid Model (Meta-Classifier) ===")
            print(classification_report(y_val, final_preds))

            # Save Transformer artifacts
            tokenizer.save_pretrained('distilbert_local')
            model_bert.save_pretrained('distilbert_local')
            with open('meta_model.pkl', 'wb') as f:
                pickle.dump(meta_clf, f)
            print("Meta-classifier and DistilBERT artifacts saved.")

        except Exception as e:
            print(f"\n[!] DistilBERT pipeline failed: {e}. Degrading to XGBoost-only.")
            meta_clf = None # Crucial reset
            TRANSFORMERS_AVAILABLE = False

    if meta_clf is None:
        print("\n=== XGBoost Only Fallback ===")
        print(classification_report(y_val, (prob_xgb_val >= 0.6).astype(int)))

    print("Saving core models...")
    with open('tfidf_vectorizer.pkl', 'wb') as f:
        pickle.dump(tfidf, f)
    with open('xgb_model.pkl', 'wb') as f:
        pickle.dump(xgb, f)

    print("\nDone! All available artifacts saved.")

if __name__ == '__main__':
    train()
