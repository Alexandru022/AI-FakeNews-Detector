import pandas as pd
import numpy as np
import re
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report
import nltk
from nltk.corpus import stopwords

print("=" * 80)
print("🤖 TRAINING ALL 5 MODELS")
print("=" * 80)

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Load data
print("\n[INFO] Loading datasets...")
true_df = pd.read_csv("True.csv")
fake_df = pd.read_csv("Fake.csv")

true_df['label'] = 1
fake_df['label'] = 0
data = pd.concat([true_df, fake_df], ignore_index=True).sample(frac=1, random_state=42)

print(f"[INFO] Total articles: {len(data)}")

# Clean text
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', str(text))
    text = text.lower()
    words = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return ' '.join(words)

print("[INFO] Cleaning text...")
data['clean_text'] = data['text'].apply(clean_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_text'], 
    data['label'], 
    test_size=0.2, 
    random_state=42,
    stratify=data['label']
)

# TF-IDF Vectorization
print("\n[INFO] Creating TF-IDF vectors...")
tfidf = TfidfVectorizer(max_features=10000, ngram_range=(1, 2))
X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"[INFO] Feature dimensions: {X_train_tfidf.shape}")

# Save TF-IDF
joblib.dump(tfidf, "tfidf_vectorizer.pkl")
print("[SAVED] tfidf_vectorizer.pkl")

# 1. Logistic Regression
print("\n[1/5] Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=1000, random_state=42)
lr_model.fit(X_train_tfidf, y_train)
lr_pred = lr_model.predict(X_test_tfidf)
lr_acc = accuracy_score(y_test, lr_pred)
print(f"  Accuracy: {lr_acc*100:.2f}%")
joblib.dump(lr_model, "logistic_model.pkl")
print("  [SAVED] logistic_model.pkl")

# 2. Random Forest
print("\n[2/5] Training Random Forest...")
rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf_model.fit(X_train_tfidf, y_train)
rf_pred = rf_model.predict(X_test_tfidf)
rf_acc = accuracy_score(y_test, rf_pred)
print(f"  Accuracy: {rf_acc*100:.2f}%")
joblib.dump(rf_model, "fake_news_model.pkl")
print("  [SAVED] fake_news_model.pkl")

# 3. Naive Bayes
print("\n[3/5] Training Naive Bayes...")
nb_model = MultinomialNB()
nb_model.fit(X_train_tfidf, y_train)
nb_pred = nb_model.predict(X_test_tfidf)
nb_acc = accuracy_score(y_test, nb_pred)
print(f"  Accuracy: {nb_acc*100:.2f}%")
joblib.dump(nb_model, "naive_bayes_model.pkl")
print("  [SAVED] naive_bayes_model.pkl")

# 4. Ensemble Voting
print("\n[4/5] Training Ensemble Voting Classifier...")
ensemble = VotingClassifier(
    estimators=[
        ('lr', lr_model),
        ('rf', rf_model),
        ('nb', nb_model)
    ],
    voting='soft'
)
ensemble.fit(X_train_tfidf, y_train)
ens_pred = ensemble.predict(X_test_tfidf)
ens_acc = accuracy_score(y_test, ens_pred)
print(f"  Accuracy: {ens_acc*100:.2f}%")
joblib.dump(ensemble, "ensemble_model.pkl")
print("  [SAVED] ensemble_model.pkl")

# Summary
print("\n" + "=" * 80)
print("MODEL COMPARISON")
print("=" * 80)
print(f"1. Logistic Regression:  {lr_acc*100:.2f}%")
print(f"2. Random Forest:        {rf_acc*100:.2f}%")
print(f"3. Naive Bayes:          {nb_acc*100:.2f}%")
print(f"4. Ensemble Voting:      {ens_acc*100:.2f}%")
print("5. LSTM:                 (train separately)")

print("\n" + "=" * 80)
print("✅ ALL MODELS SAVED SUCCESSFULLY")
print("=" * 80)
print("\nSaved files:")
print("  - tfidf_vectorizer.pkl")
print("  - logistic_model.pkl")
print("  - fake_news_model.pkl (Random Forest)")
print("  - naive_bayes_model.pkl")
print("  - ensemble_model.pkl")
print("\n" + "=" * 80)