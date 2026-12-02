import os
import sys
import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from preprocess import clean_text

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
VEC = joblib.load(os.path.join(BASE, "models", "vectorizer.joblib"))
MODELS = {
    "Logistic Regression": joblib.load(os.path.join(BASE, "models", "lr_model.joblib")),
    "Naive Bayes": joblib.load(os.path.join(BASE, "models", "nb_model.joblib")),
}

def risk_band(score):
    if score <= 30:
        return "Low"
    if score <= 60:
        return "Moderate"
    return "High"

def _top_triggers(model, model_name, x, class_idx, top_k=5):
    """Input ke kaun se phrases predicted class ki taraf sabse zyada dhakel rahe hain."""
    names = VEC.get_feature_names_out()
    row = x.tocoo()
    scores = []
    for j, val in zip(row.col, row.data):
        if model_name == "Logistic Regression":
            s = model.coef_[class_idx][j] * val          # coefficient x TF-IDF
        else:
            others = [k for k in range(len(model.classes_)) if k != class_idx]
            s = model.feature_log_prob_[class_idx][j] - np.mean(model.feature_log_prob_[others, j])
        scores.append((names[j], float(s)))
    scores = [t for t in scores if t[1] > 0]
    scores.sort(key=lambda t: t[1], reverse=True)

    picked = []
    for phrase, s in scores:
        if any(phrase in p for p, _ in picked):     # bade phrase ke andar wala chhota phrase skip
            continue
        picked = [(p, ps) for p, ps in picked if p not in phrase] + [(phrase, s)]
        if len(picked) >= top_k:
            break
    return [p for p, _ in picked]

def predict(text, model_name="Logistic Regression"):
    model = MODELS[model_name]
    cleaned = clean_text(text)
    x = VEC.transform([cleaned])
    proba = model.predict_proba(x)[0]
    classes = list(model.classes_)
    probs = {c: round(float(p), 3) for c, p in zip(classes, proba)}
    label = classes[int(np.argmax(proba))]
    p_clean = probs.get("clean", 0.0)
    score = round(100 * (1 - p_clean))
    triggers = [] if label == "clean" else _top_triggers(model, model_name, x, classes.index(label))
    return {
        "label": label,
        "probs": probs,
        "deception_score": score,
        "risk_band": risk_band(score),
        "triggers": triggers,
        "cleaned_text": cleaned,
    }

if __name__ == "__main__":
    samples = [
        "Hurry! Only 2 left, offer ends in 09:59",
        "No thanks, I don't like saving money",
        "Your order will arrive on Monday",
        "Protection plan added to your order",
        "Sale ends soon! 5 people are viewing this item",
    ]
    for s in samples:
        for mn in MODELS:
            r = predict(s, mn)
            print(f"[{mn}] {s}\n   -> {r['label']} | score {r['deception_score']} ({r['risk_band']}) | triggers: {r['triggers']}")