import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.dummy import DummyClassifier

df = pd.read_csv("FakeNewsNet.csv")

df = df.dropna(subset=["title", "source_domain", "real"])

df["combined"] = df["title"] + " " + df["source_domain"]

x = df["combined"]
y = df["real"]

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.2, random_state=42, stratify=y
)

vectorizer = TfidfVectorizer(
    max_features=10000,
    stop_words="english"
)

x_train_tfidf = vectorizer.fit_transform(x_train)
x_test_tfidf = vectorizer.transform(x_test)

model = LogisticRegression(
    max_iter=5000,
    class_weight={0: 2, 1: 1}
)
model.fit(x_train_tfidf, y_train)

y_pred = model.predict(x_test_tfidf)

print("Model Accuracy:", accuracy_score(y_test, y_pred))

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(x_train_tfidf, y_train)
print("\nDummy Accuracy:", dummy.score(x_test_tfidf, y_test))

feature_names = vectorizer.get_feature_names_out()
coefs = model.coef_[0]

top_real = np.argsort(coefs)[-10:]
top_fake = np.argsort(coefs)[:10]

print("\nTop REAL indicators:")
for i in top_real:
    print(feature_names[i])

print("\nTop FAKE indicators:")
for i in top_fake:
    print(feature_names[i])

y_shuffled = y.sample(frac=1, random_state=42)

x_train, x_test, y_train, y_test = train_test_split(
    x, y_shuffled, test_size=0.2, random_state=42
)

x_train_tfidf = vectorizer.fit_transform(x_train)
x_test_tfidf = vectorizer.transform(x_test)

model.fit(x_train_tfidf, y_train)
print("\nShuffled-label Accuracy:", model.score(x_test_tfidf, y_test))
