import pickle
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing.sequence import pad_sequences
import re
from nltk.corpus import stopwords

stop_words = set(stopwords.words('english'))

def clean_text(text):
    text = re.sub(r'[^a-zA-Z ]', '', str(text))
    text = text.lower()
    words = [w for w in text.split() if w not in stop_words and len(w) > 2]
    return ' '.join(words)

# Load model
model = load_model("lstm_model.h5")
with open('lstm_tokenizer.pkl', 'rb') as f:
    tokenizer = pickle.load(f)

# Test samples
test_samples = [
    ("FAKE", "BREAKING: Shocking conspiracy reveals aliens control government! Scientists baffled!"),
    ("REAL", "The Federal Reserve announced today that interest rates will remain unchanged at 5.25%. Fed Chairman Jerome Powell stated that the economy is showing signs of stability."),
    ("FAKE", "You won't BELIEVE what this celebrity did! Doctors HATE this one simple trick!"),
    ("REAL", "According to the latest GDP report, the economy grew by 2.8% in the third quarter, exceeding analyst expectations.")
]

print("=" * 80)
print("🧪 TESTING IMPROVED LSTM CONFIDENCE SCORES")
print("=" * 80)

for label, text in test_samples:
    cleaned = clean_text(text)
    seq = tokenizer.texts_to_sequences([cleaned])
    padded = pad_sequences(seq, maxlen=150, padding='post')
    prob = model.predict(padded, verbose=0)[0][0]
    
    prediction = "Real" if prob > 0.5 else "Fake"
    confidence = prob if prob > 0.5 else 1 - prob
    
    print(f"\n[Expected: {label}]")
    print(f"Text: {text[:80]}...")
    print(f"Prediction: {prediction} ({confidence*100:.2f}% confidence)")
    
    # Check if confidence is reasonable
    if confidence == 1.0:
        print("⚠️  WARNING: Still 100% confidence - overfitting persists")
    elif confidence > 0.95:
        print("⚠️  High confidence (>95%) - might still be overfitting")
    else:
        print("✅ Reasonable confidence - good generalization")

print("\n" + "=" * 80)