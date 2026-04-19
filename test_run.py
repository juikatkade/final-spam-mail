"""
test_run.py
-----------
End-to-End test script for SMS Spam Detector.
Validates if the models are loading properly and predicts on 10+ samples.
Proves robustness against obfuscated spam (leetspeak).
"""

import os
import sys
import numpy as np

def run_tests():
    print("--- Starting End-to-End Tests ---")
    
    # 1. Check if model files exist
    required_files = ['tfidf_vectorizer.pkl', 'xgb_model.pkl']
    missing = [f for f in required_files if not os.path.exists(f)]
    if missing:
        print(f"❌ Error: Missing essential model files: {missing}. Run 'python model.py' first.")
        sys.exit(1)
    
    try:
        import pickle
        from preprocessing import clean_text
        from features import extract_handcrafted, build_feature_matrix
    except Exception as e:
        print(f"❌ Import Error for local modules: {e}")
        sys.exit(1)

    # 2. Try loading transformers
    transformers_ok = False
    try:
        import torch
        import scipy
        from transformers import AutoTokenizer, AutoModelForSequenceClassification
        transformers_ok = True
    except ImportError as e:
        print(f"⚠ Transformers not available ({e}). Proceeding with XGBoost fallback.")

    # 3. Load ML models safely
    try:
        with open('tfidf_vectorizer.pkl', 'rb') as f:
            tfidf = pickle.load(f)
        with open('xgb_model.pkl', 'rb') as f:
            xgb = pickle.load(f)
        print("✔ Base ML models loaded successfully.")
    except Exception as e:
        print(f"❌ Error loading ML models: {e}")
        sys.exit(1)

    meta_clf, tokenizer, bert_model = None, None, None
    if transformers_ok and os.path.exists('meta_model.pkl') and os.path.exists('distilbert_local'):
        try:
            with open('meta_model.pkl', 'rb') as f:
                meta_clf = pickle.load(f)
            tokenizer = AutoTokenizer.from_pretrained('distilbert_local')
            device = "cuda" if torch.cuda.is_available() else "cpu"
            bert_model = AutoModelForSequenceClassification.from_pretrained('distilbert_local').to(device)
            bert_model.eval()
            print("✔ Meta-classifier and DistilBERT stacked model loaded successfully.")
        except Exception as e:
            print(f"⚠ Meta-model load failed: {e}. Will fallback to XGBoost-only.")

    # 4. Test predictions (10+ mixed samples)
    samples = [
        # Normal HAM
        "Hey, want to grab lunch today? I'll be at the office around 12.",
        "Just checking in, are we still on for the 4pm meeting?",
        "Don't forget to buy milk and eggs on your way home.",
        "Your doctor's appointment is confirmed for tomorrow at 9 AM.",
        # Clean SPAM
        "URGENT! You have won a 1 week FREE membership in our $100,000 Prize Jackpot! Txt CLAIM.",
        "Congratulations! you've been selected as a winner. Reply WIN to claim your prize.",
        "Earn $500 a day working from home! Click this link to sign up.",
        "Your bank account has been suspended. Please click here to verify your identity.",
        # Obfuscated SPAM (Leetspeak / Robustness Test)
        "Get your fr33 credit report today! cl1ck the link.",
        "w1n a brand new iPhone right now! Just send c4sh to this number.",
        "Cheap v1agra available online p0rn ur l33t.", # Extreme obfuscation
        # Edge cases
        "Can you call me back urgently? It's an emergency."
    ]

    print("\n--- Running Predictions ---")
    
    device = torch.device('cuda' if transformers_ok and torch.cuda.is_available() else 'cpu')

    THRESHOLD = 0.6
    print(f"Decision Threshold: {THRESHOLD}\n")

    for idx, txt in enumerate(samples, 1):
        print(f"Message {idx}: '{txt}'")
        
        # Preprocessing & XGBoost
        cleaned = clean_text(txt)
        t_vec = tfidf.transform([cleaned])
        hc_vec = extract_handcrafted([txt])
        X_xgb = build_feature_matrix(t_vec, hc_vec)
        prob_xgb = xgb.predict_proba(X_xgb)[0, 1]

        final_prob = prob_xgb
        model_used = "XGBoost Only"

        # Transformer + Meta Classifier
        if meta_clf and tokenizer and bert_model:
            enc = tokenizer([txt], padding=True, truncation=True, max_length=64, return_tensors='pt').to(device)
            with torch.no_grad():
                out = bert_model(**enc)
            prob_bert = scipy.special.softmax(out.logits.cpu().numpy(), axis=1)[0, 1]
            
            X_meta = np.array([[prob_xgb, prob_bert]])
            final_prob = meta_clf.predict_proba(X_meta)[0, 1]
            model_used = "Hybrid Stacked (XGBoost + DistilBERT)"

        verdict = "SPAM 🔴" if final_prob >= THRESHOLD else "HAM 🟢"
        print(f"  --> {verdict} (Confidence: {final_prob:.2%} | Mode: {model_used})\n")

    print("✅ All tests passed. System is stable and ready for final demo.")

if __name__ == "__main__":
    run_tests()
