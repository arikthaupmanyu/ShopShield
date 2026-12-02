import sys
sys.path.insert(0, "src")
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score
from preprocess import clean_text

test = pd.read_csv("data/test.csv")
Xt_raw, yt = test["text"].apply(clean_text), test["label"]

def fit_eval(train_file, model):
    tr = pd.read_csv(train_file)
    vec = TfidfVectorizer(ngram_range=(1, 3), sublinear_tf=True, min_df=2)
    X = vec.fit_transform(tr["text"].apply(clean_text))
    model.fit(X, tr["label"])
    pred = model.predict(vec.transform(Xt_raw))
    macro = f1_score(yt, pred, average="macro")
    per = f1_score(yt, pred, average=None, labels=["clean", "confirmshaming", "urgency_scarcity", "sneaking"], zero_division=0)
    return round(macro, 2), [round(x, 2) for x in per]

maj, _ = fit_eval("data/train.csv", DummyClassifier(strategy="most_frequent"))
nb, _ = fit_eval("data/train_plus.csv", MultinomialNB(alpha=0.1))
lr0, _ = fit_eval("data/train.csv", LogisticRegression(max_iter=1000, class_weight="balanced"))
lr1, per = fit_eval("data/train_plus.csv", LogisticRegression(max_iter=1000, class_weight="balanced"))

print("\nCopy the line below into app/index.html (replace the whole 'const RES=...' line):\n")
print(f'const RES={{models:[["Majority guess",{maj}],["NB + extra examples",{nb}],["LR (public data only)",{lr0}],["LR + extra examples",{lr1}]],'
      f'cls:[["Clean",{per[0]}],["Confirmshaming",{per[1]}],["Urgency",{per[2]}],["Sneaking",{per[3]}]]}};')
