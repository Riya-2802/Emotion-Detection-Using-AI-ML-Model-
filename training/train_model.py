import os
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


from db import get_training_data   # ✅ use your db.py

# === Load dataset from PostgreSQL via db.py ===
rows = get_training_data()  # returns list of tuples
data = pd.DataFrame(rows, columns=["text", "emotion"])

print(f"✅ Loaded {len(data)} rows from PostgreSQL")

# === Clean dataset ===
data.dropna(subset=['text', 'emotion'], inplace=True)
data['text'] = data['text'].astype(str)

# === Train-test split ===
X_train, X_test, y_train, y_test = train_test_split(
    data["text"], data["emotion"],
    test_size=0.25,
    random_state=42,
    stratify=data["emotion"]
)

# === TF-IDF ===
vectorizer = TfidfVectorizer(
    lowercase=True,
    stop_words='english',
    ngram_range=(1, 2),
    max_features=10000,
    sublinear_tf=True
)

# === Logistic Regression ===
classifier = LogisticRegression(
    max_iter=1000,
    class_weight='balanced',
    solver='lbfgs',
    C=1.0,
    random_state=42
)

# === Build pipeline ===
model = Pipeline([
    ("vectorizer", vectorizer),
    ("classifier", classifier)
])

# === Train ===
model.fit(X_train, y_train)

# === Evaluate ===
y_pred = model.predict(X_test)
print("\n📊 Classification Report:")
print(classification_report(y_test, y_pred))

# === Save model + vectorizer ===
os.makedirs("model", exist_ok=True)
joblib.dump(model.named_steps["classifier"], "model/emotion_model.pkl")
joblib.dump(model.named_steps["vectorizer"], "model/vectorizer.pkl")

print("\n✅ Model trained with PostgreSQL data and saved in /model")
