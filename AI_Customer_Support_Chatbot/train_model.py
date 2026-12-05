# ==========================================
# AI CUSTOMER SUPPORT CHATBOT
# ML MODEL TRAINING
# TF-IDF + LOGISTIC REGRESSION
# ==========================================

import pandas as pd
import joblib

from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "dataset" / "customer_queries.csv"
MODEL_PATH = BASE_DIR / "models" / "chatbot_model.pkl"

# 2. Load dataset
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

# 3. Check dataset
print("\nDataset Preview:")
print(df.head())

print("\nDataset Shape:", df.shape)
print("\nIntent Distribution:")
print(df["intent"].value_counts())

# 4. Clean data
df = df.dropna(subset=["text", "intent"])

df["text"] = df["text"].astype(str).str.strip()
df["intent"] = df["intent"].astype(str).str.strip()

df = df[(df["text"] != "") & (df["intent"] != "")]

# 5. Separate input and output
X = df["text"]
y = df["intent"]

# 6. Split into training and testing data
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

print("\nTraining samples:", len(X_train))
print("Testing samples:", len(X_test))

# 7. Create ML pipeline
model = Pipeline([
    ("tfidf", TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2)
    )),
    ("classifier", LogisticRegression(
        max_iter=1000
    ))
])

# 8. Train the model
print("\nTraining Machine Learning Model...")

model.fit(X_train, y_train)

print("Training completed!")

# 9. Evaluate model
y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\nModel Accuracy:", round(accuracy * 100, 2), "%")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    zero_division=0
))

# 10. Save the trained model
MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(model, MODEL_PATH)

print("\nModel saved successfully!")
print("Saved location:", MODEL_PATH)

# 11. Test sample questions
test_questions = [
    "Where is my parcel?",
    "I need my money back",
    "I cannot sign in",
    "I want to complain",
    "Thank you for helping me"
]

print("\nSample Predictions:")

for question in test_questions:
    prediction = model.predict([question])[0]
    probabilities = model.predict_proba([question])[0]
    confidence = max(probabilities) * 100

    print(f"\nQuestion: {question}")
    print(f"Predicted Intent: {prediction}")
    print(f"Confidence: {confidence:.2f}%")

print("\n==========================================")
print("CHATBOT MODEL TRAINING COMPLETED")
print("==========================================")