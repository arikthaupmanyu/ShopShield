import pandas as pd

train = pd.read_csv("data/train.csv")
syn = pd.read_csv("data/synthetic.csv")

both = pd.concat([train, syn], ignore_index=True)
both["key"] = both["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
both = both.drop_duplicates(subset="key").drop(columns="key")

both.to_csv("data/train_plus.csv", index=False)   # test.csv ko haath nahi lagaya
print(both["label"].value_counts())
print("source counts:\n", both["source"].value_counts())