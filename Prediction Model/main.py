import psycopg2
import joblib
import pickle
import re
import time
from datetime import datetime
import nltk
from nltk.corpus import stopwords
import numpy as np
import json
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Load ALL models
print("[LOADING] Random Forest...")
rf_model = joblib.load("fake_news_model.pkl")
print("[LOADING] TF-IDF Vectorizer...")
tfidf = joblib.load("tfidf_vectorizer.pkl")
print("[LOADING] Logistic Regression...")
lr_model = joblib.load("logistic_model.pkl")
print("[LOADING] Naive Bayes...")
nb_model = joblib.load("naive_bayes_model.pkl")
print("[LOADING] Ensemble Voting...")
ensemble_model = joblib.load("ensemble_model.pkl")
print("[LOADING] LSTM...")
lstm_model = load_model("lstm_model.h5")
with open('lstm_tokenizer.pkl', 'rb') as f:
    lstm_tokenizer = pickle.load(f)

DB_CONFIG = {
    "database": "postgres",
    "user": "postgres",
    "password": "sergiu",
    "host": "localhost",
    "port": "5432"
}

def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', str(text))
    text = text.lower()
    words = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return ' '.join(words)

def analyze_fake_news_patterns(text):
    patterns = []
    excessive_punct = len(re.findall(r'[!?]{2,}', text))
    if excessive_punct > 3:
        patterns.append(f"Excessive punctuation marks detected ({excessive_punct} instances)")
    
    caps_words = re.findall(r'\b[A-Z]{4,}\b', text)
    if len(caps_words) > 5:
        patterns.append(f"Excessive capitalization found ({len(caps_words)} all-caps words)")
    
    sensational_words = ['shocking', 'unbelievable', 'miracle', 'secret']
    found_sensational = [w for w in sensational_words if w.lower() in text.lower()]
    if found_sensational:
        patterns.append(f"Sensational language: '{', '.join(found_sensational[:3])}'")
    
    return patterns

def extract_top_features(cleaned_text, tfidf_vectorizer, trained_model):
    try:
        feature_names = tfidf_vectorizer.get_feature_names_out()
        
        if hasattr(trained_model, 'feature_importances_'):
            importances = trained_model.feature_importances_
        else:
            return json.dumps({"fake_indicators": [], "real_indicators": []})
        
        vector = tfidf_vectorizer.transform([cleaned_text])
        feature_indices = vector.nonzero()[1]
        
        contributions = []
        for idx in feature_indices:
            word = feature_names[idx]
            importance = importances[idx]
            tf_idf_value = vector[0, idx]
            score = importance * tf_idf_value
            contributions.append({'word': word, 'score': float(score)})
        
        contributions.sort(key=lambda x: x['score'], reverse=True)
        top_words = contributions[:10]
        
        features = {
            "fake_indicators": [{"word": item['word'], "score": item['score']} for item in top_words[:5]],
            "real_indicators": [{"word": item['word'], "score": item['score']} for item in top_words[5:10]]
        }
        
        return json.dumps(features)
        
    except Exception as e:
        print(f"[ERROR] Feature extraction failed: {e}")
        return json.dumps({"fake_indicators": [], "real_indicators": []})

def get_prediction_explanation(cleaned_text, original_text, prediction, confidence):
    feature_names = tfidf.get_feature_names_out()
    importances = rf_model.feature_importances_
    
    vector = tfidf.transform([cleaned_text])
    feature_indices = vector.nonzero()[1]
    
    contributions = []
    for idx in feature_indices:
        word = feature_names[idx]
        importance = importances[idx]
        tf_idf_value = vector[0, idx]
        contribution = importance * tf_idf_value
        contributions.append((word, contribution))
    
    contributions.sort(key=lambda x: x[1], reverse=True)
    patterns = analyze_fake_news_patterns(original_text)
    
    explanation = ""
    
    if prediction == 0:
        explanation += f"🚨 FAKE NEWS DETECTED (Confidence: {confidence*100:.1f}%)\n\n"
        explanation += "📊 Machine Learning Analysis:\n"
        top_words = contributions[:5]
        
        if top_words:
            explanation += "Key indicators:\n"
            for word, score in top_words:
                explanation += f"  • '{word}' (importance: {score:.3f})\n"
        
        if patterns:
            explanation += "\n⚠️ Warning Signs:\n"
            for pattern in patterns:
                explanation += f"  • {pattern}\n"
    else:
        explanation += f"✅ LIKELY AUTHENTIC (Confidence: {confidence*100:.1f}%)\n\n"
        explanation += "📊 Machine Learning Analysis:\n"
        top_words = contributions[:5]
        
        if top_words:
            explanation += "Credibility indicators:\n"
            for word, score in top_words:
                explanation += f"  • '{word}' (importance: {score:.3f})\n"
    
    return explanation

def process_pending_news():
    try:
        conn = psycopg2.connect(**DB_CONFIG)
        cursor = conn.cursor()
        cursor.execute('SET search_path TO public')
        cursor.execute("SELECT id, text FROM news WHERE status = 'pending'")
        rows = cursor.fetchall()

        if not rows:
            print("[INFO] No pending news to process.")
            conn.close()
            return

        print(f"[INFO] Found {len(rows)} pending news articles to process.")

        for news_id, original_text in rows:
            print(f"\n[PROCESSING] News ID: {news_id}")
            
            cleaned_text = clean_text(original_text)
            vector = tfidf.transform([cleaned_text])
            
            # 1. Logistic Regression
            lr_pred = lr_model.predict(vector)[0]
            lr_conf = lr_model.predict_proba(vector).max()
            lr_label = "Real" if lr_pred == 1 else "Fake"
            print(f"[LR] {lr_label} ({lr_conf*100:.1f}%)")
            
            # 2. Random Forest
            rf_pred = rf_model.predict(vector)[0]
            rf_conf = rf_model.predict_proba(vector).max()
            rf_label = "Real" if rf_pred == 1 else "Fake"
            print(f"[RF] {rf_label} ({rf_conf*100:.1f}%)")
            
            # 3. Naive Bayes
            nb_pred = nb_model.predict(vector)[0]
            nb_conf = nb_model.predict_proba(vector).max()
            nb_label = "Real" if nb_pred == 1 else "Fake"
            print(f"[NB] {nb_label} ({nb_conf*100:.1f}%)")
            
            # 4. Ensemble
            ens_pred = ensemble_model.predict(vector)[0]
            ens_conf = ensemble_model.predict_proba(vector).max()
            ens_label = "Real" if ens_pred == 1 else "Fake"
            print(f"[Ensemble] {ens_label} ({ens_conf*100:.1f}%)")
            
            # 5. LSTM
            lstm_seq = lstm_tokenizer.texts_to_sequences([cleaned_text])
            lstm_pad = pad_sequences(lstm_seq, maxlen=100, padding='post', truncating='post')
            lstm_prob = lstm_model.predict(lstm_pad, verbose=0)[0][0]
            lstm_conf = lstm_prob if lstm_prob > 0.5 else 1 - lstm_prob
            lstm_pred = 1 if lstm_prob > 0.5 else 0
            lstm_label = "Real" if lstm_pred == 1 else "Fake"
            print(f"[LSTM] {lstm_label} ({lstm_conf*100:.1f}%)")
            
            # Use RandomForest as primary (for explainability)
            explanation = get_prediction_explanation(cleaned_text, original_text, rf_pred, rf_conf)
            top_features = extract_top_features(cleaned_text, tfidf, rf_model)
            
            # Insert primary prediction_response (RandomForest)
            cursor.execute("""
                INSERT INTO prediction_response (news_id, prediction, confidence, explanation, top_features, analyzed_at)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (news_id, rf_label, float(rf_conf), explanation, top_features, datetime.now()))
            
            # Insert all 5 model predictions
            models = [
                ("Logistic Regression", lr_label, lr_conf),
                ("Random Forest", rf_label, rf_conf),
                ("Naive Bayes", nb_label, nb_conf),
                ("Ensemble Voting", ens_label, ens_conf),
                ("LSTM", lstm_label, lstm_conf)
            ]
            
            for model_name, prediction, confidence in models:
                cursor.execute("""
                    INSERT INTO model_predictions (news_id, model_name, prediction, confidence, analyzed_at)
                    VALUES (%s, %s, %s, %s, %s)
                """, (news_id, model_name, prediction, float(confidence), datetime.now()))
            
            cursor.execute("UPDATE news SET status = 'processed' WHERE id = %s", (news_id,))
            print("-" * 80)

        conn.commit()
        cursor.close()
        conn.close()
        print(f"[SUCCESS] Processed {len(rows)} articles successfully.\n")
        
    except Exception as e:
        print(f"[ERROR] {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    print("=" * 80)
    print("🤖 MULTI-MODEL FAKE NEWS DETECTION (ALL 5 MODELS)")
    print("=" * 80)
    print("[STARTUP] Loading all models...")
    print("=" * 80 + "\n")
    
    while True:
        try:
            process_pending_news()
            time.sleep(10)
        except KeyboardInterrupt:
            print("\n[SHUTDOWN] Processor stopped.")
            break
        except Exception as e:
            print(f"[ERROR] {e}")
            time.sleep(10)