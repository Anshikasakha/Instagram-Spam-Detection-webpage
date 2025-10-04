import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import classification_report
import pickle
import os

# Load dataset
df = pd.read_csv("instagram_spam_dataset.csv")

# Preprocessing (basic)
df['comment'] = df['comment'].str.lower()

# Features and labels
x = df['comment']
y = df['label']

# Vectorize text using TF-IDF
vectorizer = TfidfVectorizer(stop_words='english')
x_vec = vectorizer.fit_transform(x)

# Train-test split
x_train, x_test, y_train, y_test = train_test_split(x_vec, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(x_train, y_train)

# Evaluate
y_pred = model.predict(x_test)
print(classification_report(y_test, y_pred))

# Save model and vectorizer
model_path = os.path.join(os.path.dirname(__file__), "spam_detector.pkl")
vectorizer_path = os.path.join(os.path.dirname(__file__), "vectorizer.pkl")

with open(model_path, "wb") as f:
    pickle.dump(model, f)

with open(vectorizer_path, "wb") as f:
    pickle.dump(vectorizer, f)

print("✅ Model and vectorizer saved successfully!")
