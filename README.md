<div align="center">

# 🛡️ ShopShield

### Is this checkout pushing you?

Paste any checkout text. ShopShield flags the dark pattern, scores how deceptive it is,<br>and **highlights the exact words that gave it away.**

<br>

[![Live Demo](https://img.shields.io/badge/▶_LIVE_DEMO-shopshield--five.vercel.app-d9382e?style=for-the-badge)](https://shopshield-five.vercel.app)

![Python](https://img.shields.io/badge/Python-3776AB?style=flat-square&logo=python&logoColor=white)
![Flask](https://img.shields.io/badge/Flask-000000?style=flat-square&logo=flask&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![Vercel](https://img.shields.io/badge/Deployed_on-Vercel-000000?style=flat-square&logo=vercel&logoColor=white)
![Accuracy](https://img.shields.io/badge/Accuracy-97.3%25-2ea44f?style=flat-square)
![No GPU](https://img.shields.io/badge/GPU-not_needed-555555?style=flat-square)

<br>

<img src="screenshot.png" alt="ShopShield screenshot" width="900">

</div>

<br>

## 🚨 The problem

Checkout pages are written to rush you, sneak in extras and guilt you out of saying no. In India these are now regulated under the **CCPA Dark Patterns Guidelines, 2023**, but there is no simple tool to check the wording. ShopShield is that tool, and it **explains every decision** instead of just returning a label.

## 🔍 What it catches

| | Pattern | Looks like | CCPA 2023 |
|:-:|---|---|---|
| ⏳ | **Fake urgency / scarcity** | *"Hurry! Only 2 left, offer ends in 09:59"* | False urgency |
| 🧾 | **Sneaking / hidden fees** | *"Protection plan added to your order"* | Basket sneaking, drip pricing |
| 😔 | **Confirmshaming** | *"No thanks, I don't like saving money"* | Confirmshaming |
| ✅ | **Clean** | *"Your order will arrive on Monday"* | none |

## ✨ What you get for every input

- 🏷️ **Category** of the text
- 📊 **Deception Score (0–100)**, banded Low / Moderate / High
- 🖍️ **Trigger phrases**: the exact n-grams behind the flag. No black box.
- 🔀 Switch between **Logistic Regression** and **Naive Bayes**
- 📂 **Batch audit** for many lines at once

## ⚙️ How it works

```mermaid
flowchart LR
    A[Checkout text] --> B[Clean and normalise]
    B --> C[TF-IDF<br/>1-3 grams]
    C --> D[Classifier<br/>LR / NB]
    D --> E[Category]
    D --> F[Deception Score]
    D --> G[Trigger phrases]
```

1. **Clean:** prices, times and numbers become tokens (`pricetok`, `timetok`, `numtok`), so the model learns the *pattern*, not the number. Negations like "no" and "don't" are kept, since confirmshaming depends on them.
2. **Vectorise:** TF-IDF over word 1–3 grams captures cues like *"no thanks, I"* and *"ends soon"*.
3. **Classify:** Logistic Regression or Multinomial Naive Bayes.
4. **Explain:** phrases ranked by `coefficient × TF-IDF` (LR) or class log-probability ratio (NB).

Lightweight by design: runs on a plain CPU and answers instantly.

## 📈 Results

Held-out test set of 370 snippets.

| Model | Accuracy | Macro-F1 |
|---|:-:|:-:|
| **Logistic Regression** | **97.3%** | **0.81** |
| Naive Bayes | 96.2% | 0.73 |

> ⚠️ The test set has only 3 sneaking examples, so macro-F1 is noisy for that class. Read these numbers as indicative. More sneaking data is the next improvement.

## 🚀 Run it locally

```bash
git clone https://github.com/arikthaupmanyu/ShopShield.git
cd ShopShield
python -m venv venv
venv\Scripts\activate        # Mac/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open **http://127.0.0.1:5000**. To retrain the models: `python src/train.py`

<details>
<summary><b>🔌 API</b></summary>

```http
POST /predict
Content-Type: application/json

{ "text": "Hurry! Only 2 left", "model": "Logistic Regression" }
```

Returns `label`, `probs`, `deception_score`, `risk_band`, `triggers`, `cleaned_text`.

</details>

<details>
<summary><b>📁 Project structure</b></summary>

```
app.py            Flask server (serves the UI and /predict)
app/index.html    Frontend
src/              preprocess, train, predict
models/           Trained vectorizer + classifiers
data/             Training and test data
vercel.json       Vercel deployment config
```

</details>

## ⚠️ Limitations

- **Text only.** Layout, colours, pre-ticked boxes and live timers can't be seen.
- **Wording, not truth.** A real "only 2 left" looks like a fake one. A high score means *suspicious wording*, not a proven violation.
- **English only** for now.
- Decision support, not legal advice.

## 🗺️ Roadmap

- [ ] Browser extension that flags dark patterns while you shop
- [ ] Hindi and Hinglish support
- [ ] More CCPA patterns: nagging, subscription trap, forced action
- [ ] NLTK lemmatization and a DistilBERT comparison

## 👥 Team

**Ariktha Upmanyu** · **Dimpal** · **Arti Saraswat** · **Prachi Baghel**

B.Tech CSE (AI & ML) · GLA University, Mathura

<div align="center">

<sub>Built to make checkout pages a little more honest.</sub>

</div>
