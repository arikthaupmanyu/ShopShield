# ShopShield

**Is this checkout pushing you?** Paste any checkout text. ShopShield tells you if it's a dark pattern, scores how deceptive it is, and highlights the exact phrases that gave it away.

**[Live demo → shopshield-five.vercel.app](https://shopshield-five.vercel.app)**

![ShopShield screenshot](screenshot.png)

---

## What it catches

| Category | Example | CCPA 2023 pattern |
|---|---|---|
| **Fake urgency / scarcity** | "Hurry! Only 2 left, offer ends in 09:59" | False urgency |
| **Sneaking / hidden fees** | "Protection plan added to your order" | Basket sneaking, drip pricing |
| **Confirmshaming** | "No thanks, I don't like saving money" | Confirmshaming |
| **Clean** | "Your order will arrive on Monday" | none |

## What you get for every input

- **Category** of the text
- **Deception Score (0–100)** = `100 × (1 − P(clean))`, shown as Low / Moderate / High risk
- **Trigger phrases**: the exact n-grams that pushed the model to its decision. No black box.
- Choice of **Logistic Regression** or **Naive Bayes**

## How it works

```
checkout text → clean & normalise → TF-IDF (1–3 grams) → classifier → score + trigger phrases
```

1. **Clean:** lowercase, strip HTML, replace prices, times and numbers with tokens (`pricetok`, `timetok`, `numtok`) so the model learns the pattern, not the number. Negations like "no" and "don't" are kept, because confirmshaming depends on them.
2. **Vectorise:** TF-IDF over word 1–3 grams, so cues like "no thanks, I" and "ends soon" are captured.
3. **Classify:** Logistic Regression or Multinomial Naive Bayes.
4. **Explain:** Logistic Regression ranks phrases by `coefficient × TF-IDF`. Naive Bayes uses class log-probability ratios.

Runs on a plain CPU. No GPU, no heavy model downloads, instant responses.

## Results

Evaluated on a held-out test set of 370 snippets:

| Model | Accuracy | Macro-F1 |
|---|---|---|
| Logistic Regression | 97.3% | 0.81 |
| Naive Bayes | 96.2% | 0.73 |

> The test set contains only 3 sneaking examples, so the macro-F1 for that class is noisy. Treat these numbers as indicative, not final. More data for the sneaking class is the next improvement.

## Run it locally

```bash
git clone https://github.com/arikthaupmanyu/ShopShield.git
cd ShopShield
python -m venv venv
venv\Scripts\activate          # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

To retrain the models: `python src/train.py`

## API

```http
POST /predict
Content-Type: application/json

{ "text": "Hurry! Only 2 left", "model": "Logistic Regression" }
```

Returns `label`, `probs`, `deception_score`, `risk_band`, `triggers`, `cleaned_text`.

## Project structure

```
app.py            Flask server (serves the UI and /predict)
app/index.html    Frontend
src/              preprocess, train, predict
models/           Trained vectorizer + classifiers
data/             Training and test data
vercel.json       Vercel deployment config
```

## Limitations

- **Text only.** Layout, colours, pre-ticked boxes and live timers can't be seen.
- **Wording, not truth.** A real "only 2 left" looks like a fake one. A high score means *suspicious wording*, not a proven violation.
- **English only** for now. Hindi and Hinglish are future scope.
- Decision support, not legal advice.

## Roadmap

- Browser extension that flags dark patterns while you shop
- Hindi / Hinglish support
- More CCPA patterns: nagging, subscription trap, forced action
- NLTK lemmatization and a DistilBERT comparison

## Built with

Python · Flask · scikit-learn · pandas · NumPy · Vercel

## Team

Ariktha Upmanyu · Dimpal · Arti Saraswat · Prachi Baghel
B.Tech CSE (AI & ML), GLA University, Mathura
