import psycopg2
import joblib
import re
import time
from datetime import datetime
import nltk
from nltk.corpus import stopwords
import numpy as np
import json
import shap

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

model = joblib.load("fake_news_model.pkl")
tfidf = joblib.load("tfidf_vectorizer.pkl")

DB_CONFIG = {
    "database": "postgres",
    "user": "postgres",
    "password": "123321",
    "host": "localhost",
    "port": "5432"
}

def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', str(text))
    text = text.lower()
    words = [w for w in text.split() if w not in stop_words]
    return ' '.join(words)

def analyze_fake_news_patterns(text):
    patterns = []
    
    excessive_punct = len(re.findall(r'[!?]{2,}', text))
    if excessive_punct > 3:
        patterns.append(f"Excessive punctuation marks detected ({excessive_punct} instances)")
    
    caps_words = re.findall(r'\b[A-Z]{4,}\b', text)
    if len(caps_words) > 5:
        patterns.append(f"Excessive capitalization found ({len(caps_words)} all-caps words)")
    
    sensational_words = ['shocking', 'unbelievable', 'miracle', 'secret', 'they don\'t want you to know']
    found_sensational = [w for w in sensational_words if w.lower() in text.lower()]
    if found_sensational:
        patterns.append(f"Sensational language: '{', '.join(found_sensational[:3])}'")
    
    vague_sources = ['sources say', 'experts claim', 'many people say', 'they say', 'rumor has it']
    found_vague = [s for s in vague_sources if s in text.lower()]
    if found_vague:
        patterns.append(f"Vague source attribution: '{', '.join(found_vague[:2])}'")
    
    word_count = len(text.split())
    if word_count < 50:
        patterns.append(f"Unusually short article ({word_count} words)")
    
    return patterns

def extract_top_features_shap(cleaned_text, prediction, tfidf_vectorizer, trained_model):
    try:
        vector = tfidf_vectorizer.transform([cleaned_text])
        
        if hasattr(trained_model, 'estimators_'):
            explainer = shap.TreeExplainer(trained_model)
            shap_values = explainer.shap_values(vector.toarray())
            
            if isinstance(shap_values, list):
                shap_vals = shap_values[1][0]
            else:
                shap_vals = shap_values[0]
        else:
            return extract_top_features_fallback(cleaned_text, prediction, tfidf_vectorizer, trained_model)
        
        feature_names = tfidf_vectorizer.get_feature_names_out()
        feature_indices = vector.nonzero()[1]
        
        contributions = []
        for idx in feature_indices:
            word = feature_names[idx]
            shap_value = abs(shap_vals[idx])
            contributions.append({'word': word, 'score': float(shap_value)})
        
        contributions.sort(key=lambda x: x['score'], reverse=True)
        
        top_features = contributions[:10]
        
        features = {
            "fake_indicators": [{"word": item['word'], "score": item['score']} for item in top_features[:5]],
            "real_indicators": [{"word": item['word'], "score": item['score']} for item in top_features[5:10]]
        }
        
        return json.dumps(features)
        
    except Exception as e:
        print(f"[ERROR] SHAP extraction failed: {e}")
        print("[INFO] Falling back to feature importance method...")
        return extract_top_features_fallback(cleaned_text, prediction, tfidf_vectorizer, trained_model)

def extract_top_features_fallback(cleaned_text, prediction, tfidf_vectorizer, trained_model):
    try:
        feature_names = tfidf_vectorizer.get_feature_names_out()
        
        if hasattr(trained_model, 'feature_importances_'):
            importances = trained_model.feature_importances_
        elif hasattr(trained_model, 'coef_'):
            importances = np.abs(trained_model.coef_[0])
        elif hasattr(trained_model, 'estimators_'):
            if hasattr(trained_model.estimators_[0], 'feature_importances_'):
                importances = trained_model.feature_importances_
            elif hasattr(trained_model.estimators_[0], 'coef_'):
                importances = np.abs(trained_model.estimators_[0].coef_[0])
            else:
                return json.dumps({"fake_indicators": [], "real_indicators": []})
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
        print(f"[ERROR] Fallback feature extraction failed: {e}")
        return json.dumps({"fake_indicators": [], "real_indicators": []})

def get_prediction_explanation(cleaned_text, original_text, prediction, confidence, tfidf_vectorizer, trained_model):
    
    feature_names = tfidf_vectorizer.get_feature_names_out()
    
    if hasattr(trained_model, 'feature_importances_'):
        importances = trained_model.feature_importances_
    elif hasattr(trained_model, 'coef_'):
        importances = np.abs(trained_model.coef_[0])
    elif hasattr(trained_model, 'estimators_'):
        if hasattr(trained_model.estimators_[0], 'feature_importances_'):
            importances = trained_model.feature_importances_
        elif hasattr(trained_model.estimators_[0], 'coef_'):
            importances = np.abs(trained_model.estimators_[0].coef_[0])
        else:
            importances = np.zeros(len(feature_names))
    else:
        importances = np.zeros(len(feature_names))
    
    vector = tfidf_vectorizer.transform([cleaned_text])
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
        explanation += "📊 SHAP Explainability Analysis:\n"
        top_words = contributions[:5]
        
        if top_words:
            explanation += "The article contains language patterns commonly found in fake news:\n"
            for word, score in top_words:
                explanation += f"  • '{word}' (SHAP importance: {score:.3f})\n"
        
        if patterns:
            explanation += "\n⚠️ Additional Warning Signs:\n"
            for pattern in patterns:
                explanation += f"  • {pattern}\n"
        else:
            explanation += "\nNo additional red flags detected by pattern analysis.\n"
            
        explanation += "\n💡 Recommendation: Verify this information from trusted news sources before sharing."
        
    else:
        explanation += f"✅ LIKELY AUTHENTIC NEWS (Confidence: {confidence*100:.1f}%)\n\n"
        explanation += "📊 SHAP Explainability Analysis:\n"
        top_words = contributions[:5]
        
        if top_words:
            explanation += "The article uses language consistent with credible journalism:\n"
            for word, score in top_words:
                explanation += f"  • '{word}' (SHAP importance: {score:.3f})\n"
        
        if patterns:
            explanation += "\n⚠️ Minor Concerns Detected:\n"
            for pattern in patterns:
                explanation += f"  • {pattern}\n"
            explanation += "\nThese don't necessarily indicate fake news, but exercise critical thinking.\n"
        else:
            explanation += "\n✓ No obvious fake news patterns detected.\n"
        
        explanation += "\n💡 Note: Even authentic-looking articles should be cross-referenced with multiple sources."
    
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
            prediction = model.predict(vector)[0]
            confidence = model.predict_proba(vector).max()
            label = "Real" if prediction == 1 else "Fake"
            
            explanation = get_prediction_explanation(cleaned_text, original_text, prediction, confidence, tfidf, model)
            top_features = extract_top_features_shap(cleaned_text, prediction, tfidf, model)
            
            cursor.execute("""
                INSERT INTO prediction_response (news_id, prediction, confidence, explanation, top_features, analyzed_at)
                VALUES (%s, %s, %s, %s, %s, %s)
            """, (news_id, label, float(confidence), explanation, top_features, datetime.now()))
            
            cursor.execute("UPDATE news SET status = 'processed' WHERE id = %s", (news_id,))
            
            print(f"[RESULT] News ID {news_id} → {label} (Confidence: {confidence*100:.1f}%)")
            print(f"[SHAP FEATURES] {top_features}\n")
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
    print("🤖 FAKE NEWS DETECTION - WITH SHAP EXPLAINABILITY")
    print("=" * 80)
    print("[STARTUP] Loading model and starting continuous monitoring...")
    print("=" * 80 + "\n")
    
    while True:
        try:
            process_pending_news()
            time.sleep(10)
        except KeyboardInterrupt:
            print("\n[SHUTDOWN] Processor stopped by user.")
            break
        except Exception as e:
            print(f"[ERROR] Unexpected error: {e}")
            time.sleep(10)