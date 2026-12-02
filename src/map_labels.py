import re
import pandas as pd
from sklearn.model_selection import train_test_split

df = pd.read_csv("data/dataset.tsv", sep="\t")

# Confirmshaming = Misdirection rows jo guilt-style "decline" button jaise lagte hain
CS = re.compile(
    r"\bno[,.!]?\s*thank|\bnah\b|^i (don.?t|do not|dont|'ll|will|hate|prefer|like)|"
    r"^\[?no[, ]|i.?d rather|i hate|i despise|not interested",
    re.IGNORECASE,
)

def map_label(row):
    cat, text = row["Pattern Category"], str(row["text"])
    if cat == "Not Dark Pattern":
        return "clean"
    if cat in ("Urgency", "Scarcity"):
        return "urgency_scarcity"
    if cat == "Sneaking":
        return "sneaking"
    if cat == "Misdirection" and CS.search(text.strip()):
        return "confirmshaming"
    return None   # Social Proof, Obstruction, Forced Action etc. = scope se bahar

df["new_label"] = df.apply(map_label, axis=1)
out = df.dropna(subset=["new_label"]).copy()

# Duplicates hatao (capital/small letters aur extra spaces ignore karke)
out["key"] = out["text"].str.lower().str.replace(r"\s+", " ", regex=True).str.strip()
out = out.drop_duplicates(subset="key")

final = pd.DataFrame({"text": out["text"].str.strip(), "label": out["new_label"], "source": "ecdp"})
print(final["label"].value_counts())

train, test = train_test_split(final, test_size=0.2, stratify=final["label"], random_state=42)
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
print("train:", len(train), "test:", len(test))