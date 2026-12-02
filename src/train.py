import sys
import os
os.makedirs("models", exist_ok=True)
sys.path.insert(0, "src")
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, f1_score
from preprocess import clean_text

train = pd.read_csv("data/train_plus.csv")
test = pd.read_csv("data/test.csv")

X_train = train["text"].apply(clean_text)
X_test = test["text"].apply(clean_text)
y_train, y_test = train["label"], test["label"]

# Text ko numbers mein badlo (TF-IDF, 1 se 3 word ke phrases)
vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2)
Xtr = vec.fit_transform(X_train)
Xte = vec.transform(X_test)

models = {
    "Majority (dummy)": DummyClassifier(strategy="most_frequent"),
    "Naive Bayes": MultinomialNB(alpha=0.1),
    "Logistic Regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
}

for name, m in models.items():
    m.fit(Xtr, y_train)
    pred = m.predict(Xte)
    print("=" * 50)
    print(name, "| macro-F1 =", round(f1_score(y_test, pred, average="macro"), 3))
    if name != "Majority (dummy)":
        print(classification_report(y_test, pred, zero_division=0))

# Models save karo
joblib.dump(vec, "models/vectorizer.joblib")
joblib.dump(models["Logistic Regression"], "models/lr_model.joblib")
joblib.dump(models["Naive Bayes"], "models/nb_model.joblib")
print("Models saved in models/")