import pandas as pd
import numpy as np
import re
import nltk
from nltk.corpus import stopwords
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense, Dropout, Bidirectional, SpatialDropout1D
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.utils import class_weight
import pickle

print("=" * 80)
print("🤖 TRAINING FIXED LSTM MODEL - ULTRA CONSERVATIVE")
print("=" * 80)

nltk.download('stopwords', quiet=True)
stop_words = set(stopwords.words('english'))

# Load datasets
print("\n[INFO] Loading datasets...")
true_df = pd.read_csv("True.csv")
fake_df = pd.read_csv("Fake.csv")

true_df['label'] = 1
fake_df['label'] = 0
data = pd.concat([true_df, fake_df], ignore_index=True).sample(frac=1, random_state=42)

print(f"[INFO] Total articles: {len(data)}")
print(f"[INFO] Real articles: {len(true_df)}")
print(f"[INFO] Fake articles: {len(fake_df)}")

# Text cleaning
def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', str(text))
    text = text.lower()
    words = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return ' '.join(words)

print("\n[INFO] Cleaning text...")
data['clean_text'] = data['text'].apply(clean_text)

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    data['clean_text'], 
    data['label'], 
    test_size=0.2, 
    random_state=42,
    stratify=data['label']
)

# Check class balance
print(f"\n[INFO] Training set class distribution:")
print(f"  Fake (0): {(y_train == 0).sum()} ({(y_train == 0).sum() / len(y_train) * 100:.1f}%)")
print(f"  Real (1): {(y_train == 1).sum()} ({(y_train == 1).sum() / len(y_train) * 100:.1f}%)")

# Calculate class weights
class_weights = class_weight.compute_class_weight(
    class_weight='balanced',
    classes=np.unique(y_train),
    y=y_train
)
class_weight_dict = {0: class_weights[0], 1: class_weights[1]}
print(f"[INFO] Class weights: {class_weight_dict}")

# Tokenization - VERY CONSERVATIVE
print("\n[INFO] Tokenizing text...")
max_words = 3000   # Reduced from 5000
max_len = 100      # Reduced from 150

tokenizer = Tokenizer(num_words=max_words, oov_token="<OOV>")
tokenizer.fit_on_texts(X_train)

X_train_seq = tokenizer.texts_to_sequences(X_train)
X_test_seq = tokenizer.texts_to_sequences(X_test)

X_train_pad = pad_sequences(X_train_seq, maxlen=max_len, padding='post', truncating='post')
X_test_pad = pad_sequences(X_test_seq, maxlen=max_len, padding='post', truncating='post')

print(f"[INFO] Vocabulary size: {min(len(tokenizer.word_index), max_words)}")
print(f"[INFO] Sequence length: {max_len}")

# Build ULTRA SIMPLE LSTM
print("\n[INFO] Building ultra-simple LSTM model...")
model = Sequential([
    Embedding(input_dim=max_words, output_dim=32, input_length=max_len),
    SpatialDropout1D(0.4),
    LSTM(16, dropout=0.5, recurrent_dropout=0.5),
    Dense(16, activation='relu'),
    Dropout(0.6),
    Dense(1, activation='sigmoid')
])

# Use lower learning rate
optimizer = Adam(learning_rate=0.0005)

model.compile(
    optimizer=optimizer,
    loss='binary_crossentropy',
    metrics=['accuracy']
)

print("\n[INFO] Model architecture:")
model.summary()

# Callbacks
early_stop = EarlyStopping(
    monitor='val_loss',
    patience=3,
    restore_best_weights=True,
    verbose=1
)

reduce_lr = ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.5,
    patience=2,
    min_lr=0.00001,
    verbose=1
)

# Train model with class weights
print("\n[INFO] Training ultra-conservative LSTM...")
print("[INFO] This will take 10-15 minutes...")

history = model.fit(
    X_train_pad, 
    y_train,
    epochs=15,
    batch_size=64,
    validation_split=0.2,
    class_weight=class_weight_dict,
    callbacks=[early_stop, reduce_lr],
    verbose=1
)

# Evaluate
print("\n[INFO] Evaluating model on test set...")
y_pred_prob = model.predict(X_test_pad)
y_pred = (y_pred_prob > 0.5).astype(int).flatten()

accuracy = accuracy_score(y_test, y_pred)

print("\n" + "=" * 80)
print("FIXED LSTM MODEL EVALUATION")
print("=" * 80)
print(f"\nTest Accuracy: {accuracy:.4f} ({accuracy*100:.2f}%)")

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=['Fake', 'Real']))

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred)
print(f"  True Negatives (Fake correctly identified): {cm[0][0]}")
print(f"  False Positives (Fake predicted as Real): {cm[0][1]}")
print(f"  False Negatives (Real predicted as Fake): {cm[1][0]}")
print(f"  True Positives (Real correctly identified): {cm[1][1]}")

# Detailed confidence check
print("\n" + "=" * 80)
print("CONFIDENCE DISTRIBUTION CHECK")
print("=" * 80)

test_samples = [
    ("FAKE", "BREAKING: Shocking conspiracy reveals aliens control government! Scientists baffled!"),
    ("REAL", "The Federal Reserve announced today that interest rates will remain unchanged at 5.25 percent."),
    ("FAKE", "You won't BELIEVE what this celebrity did! Doctors HATE this one simple trick!"),
    ("REAL", "According to the latest GDP report, the economy grew by 2.8 percent in the third quarter.")
]

for label, sample in test_samples:
    cleaned = clean_text(sample)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=max_len, padding='post')
    prob = model.predict(padded, verbose=0)[0][0]
    
    prediction = "Real" if prob > 0.5 else "Fake"
    confidence = prob if prob > 0.5 else 1 - prob
    
    print(f"\n[Expected: {label}]")
    print(f"Sample: {sample[:70]}...")
    print(f"Raw probability: {prob:.4f}")
    print(f"Prediction: {prediction} ({confidence*100:.2f}% confidence)")
    
    if abs(confidence - 1.0) < 0.01:
        print("❌ STILL 100% - Model broken")
    elif confidence > 0.98:
        print("⚠️  Very high confidence (>98%)")
    elif confidence > 0.90:
        print("⚠️  High confidence (>90%)")
    else:
        print("✅ Reasonable confidence")

# Check prediction distribution
print("\n" + "=" * 80)
print("PREDICTION DISTRIBUTION")
print("=" * 80)
fake_count = (y_pred == 0).sum()
real_count = (y_pred == 1).sum()
print(f"Predicted Fake: {fake_count} ({fake_count/len(y_pred)*100:.1f}%)")
print(f"Predicted Real: {real_count} ({real_count/len(y_pred)*100:.1f}%)")

if fake_count == len(y_pred) or real_count == len(y_pred):
    print("❌ MODEL IS BROKEN - Predicting only one class!")
else:
    print("✅ Model predicts both classes")

# Save model
print("\n[INFO] Saving fixed LSTM model...")
model.save('lstm_model.h5')
with open('lstm_tokenizer.pkl', 'wb') as f:
    pickle.dump(tokenizer, f)

print("\n[SUCCESS] Training complete!")
print(f"  Model saved: lstm_model.h5")
print(f"  Tokenizer saved: lstm_tokenizer.pkl")
print(f"  Test Accuracy: {accuracy*100:.2f}%")
print("\n" + "=" * 80)