import pandas as pd
import numpy as np
import re
import joblib

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# -----------------------------
# Load Dataset
# -----------------------------
data = pd.read_csv("emails.csv")

# -----------------------------
# Feature Extraction
# -----------------------------
def extract_features(email):
    features = {}

    # Count URLs
    features['url_count'] = len(re.findall(r'http[s]?://', email))

    # Suspicious keywords
    suspicious_words = ['urgent', 'verify', 'password', 'bank', 'login', 'free']

    features['suspicious_words'] = sum(
        word in email.lower() for word in suspicious_words
    )

    return features

# Custom features
feature_df = data['text'].apply(
    lambda x: pd.Series(extract_features(x))
)

# TF-IDF text features
tfidf = TfidfVectorizer(max_features=3000)

X_text = tfidf.fit_transform(data['text'])

# Combine text + custom features
X = np.hstack((X_text.toarray(), feature_df.values))

y = data['label']

# -----------------------------
# Train/Test Split
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42
)

# -----------------------------
# Train Model
# -----------------------------
model = LogisticRegression(max_iter=1000)

model.fit(X_train, y_train)

joblib.dump(model, "phishing_model.pkl")

# -----------------------------
# Predictions
# -----------------------------
y_pred = model.predict(X_test)

# -----------------------------
# Evaluation
# -----------------------------
print("\nAccuracy:")
print(accuracy_score(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

# -----------------------------
# Test with Custom Email
# -----------------------------
while True:
    email = input("\nEnter an email message (or type 'exit'): ")

    if email.lower() == "exit":
        break

    # Extract features
    custom_feature = extract_features(email)

    custom_text = tfidf.transform([email])

    custom_data = np.hstack((
        custom_text.toarray(),
        np.array([[custom_feature['url_count'],
                   custom_feature['suspicious_words']]])
    ))

    prediction = model.predict(custom_data)

    if prediction[0] == 1:
        print("[!] Phishing Email Detected")
    else:
        print("[OK] Safe Email")
