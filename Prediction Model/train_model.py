import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import joblib
import numpy as np

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# Load datasets
print("[INFO] Loading datasets...")
true_df = pd.read_csv("True.csv")
fake_df = pd.read_csv("Fake.csv")

true_df['label'] = 1  # Real
fake_df['label'] = 0  # Fake
data = pd.concat([true_df, fake_df], ignore_index=True).sample(frac=1, random_state=42)

print(f"[INFO] Total articles: {len(data)}")
print(f"[INFO] Real articles: {len(true_df)}")
print(f"[INFO] Fake articles: {len(fake_df)}")

# Enhanced text cleaning
def clean_text(text):
    """Enhanced text preprocessing"""
    # Remove URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', str(text), flags=re.MULTILINE)
    # Remove email addresses
    text = re.sub(r'\S+@\S+', '', text)
    # Remove special characters and digits
    text = re.sub(r'[^a-zA-Z ]', '', text)
    # Convert to lowercase
    text = text.lower()
    # Remove stopwords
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
    stratify=data['label']  # Ensure balanced split
)

# TF-IDF Vectorization with better parameters
print("[INFO] Vectorizing text...")
tfidf = TfidfVectorizer(
    max_features=10000,  # Increased from 5000
    ngram_range=(1, 2),  # Include bigrams
    min_df=2,            # Ignore rare words
    max_df=0.8           # Ignore too common words
)

X_train_tfidf = tfidf.fit_transform(X_train)
X_test_tfidf = tfidf.transform(X_test)

print(f"[INFO] Feature dimensions: {X_train_tfidf.shape}")

# Train multiple models
print("\n[INFO] Training models...")

# 1. Logistic Regression (your current model)
print("  - Training Logistic Regression...")
lr_model = LogisticRegression(max_iter=500, C=1.0, random_state=42)
lr_model.fit(X_train_tfidf, y_train)

# 2. Random Forest
print("  - Training Random Forest...")
rf_model = RandomForestClassifier(
    n_estimators=100,
    max_depth=50,
    min_samples_split=5,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train_tfidf, y_train)

# 3. Naive Bayes
print("  - Training Naive Bayes...")
nb_model = MultinomialNB(alpha=0.1)
nb_model.fit(X_train_tfidf, y_train)

# 4. Ensemble Model (Voting Classifier)
print("  - Creating Ensemble Model...")
ensemble_model = VotingClassifier(
    estimators=[
        ('lr', lr_model),
        ('rf', rf_model),
        ('nb', nb_model)
    ],
    voting='soft',  # Use probability voting
    weights=[2, 2, 1]  # Give more weight to LR and RF
)
ensemble_model.fit(X_train_tfidf, y_train)

# Evaluate all models
print("\n" + "="*80)
print("MODEL EVALUATION")
print("="*80)

models = {
    'Logistic Regression': lr_model,
    'Random Forest': rf_model,
    'Naive Bayes': nb_model,
    'Ensemble (Best)': ensemble_model
}

best_model = None
best_accuracy = 0
best_name = ""

for name, model in models.items():
    y_pred = model.predict(X_test_tfidf)
    accuracy = accuracy_score(y_test, y_pred)
    
    print(f"\n{name}:")
    print(f"  Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Classification report
    print("\n  Classification Report:")
    report = classification_report(y_test, y_pred, target_names=['Fake', 'Real'])
    for line in report.split('\n'):
        print(f"    {line}")
    
    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    print(f"\n  Confusion Matrix:")
    print(f"    True Negatives (Fake correctly identified): {cm[0][0]}")
    print(f"    False Positives (Fake predicted as Real): {cm[0][1]}")
    print(f"    False Negatives (Real predicted as Fake): {cm[1][0]}")
    print(f"    True Positives (Real correctly identified): {cm[1][1]}")
    
    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_model = model
        best_name = name

print("\n" + "="*80)
print(f"BEST MODEL: {best_name} with {best_accuracy*100:.2f}% accuracy")
print("="*80)

# Cross-validation for best model
print(f"\n[INFO] Running 5-fold cross-validation on {best_name}...")
cv_scores = cross_val_score(best_model, X_train_tfidf, y_train, cv=5, scoring='accuracy')
print(f"  Cross-validation scores: {cv_scores}")
print(f"  Mean CV accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Save the best model
print(f"\n[INFO] Saving {best_name} as production model...")
joblib.dump(best_model, "fake_news_model.pkl")
joblib.dump(tfidf, "tfidf_vectorizer.pkl")

print("\n[SUCCESS] Model training complete!")
print(f"  Best Model: {best_name}")
print(f"  Test Accuracy: {best_accuracy*100:.2f}%")
print(f"  Files saved: fake_news_model.pkl, tfidf_vectorizer.pkl")