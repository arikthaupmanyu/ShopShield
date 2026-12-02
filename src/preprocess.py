import re

def clean_text(text):
    """Checkout text ko saaf karta hai. Input: string, Output: string."""
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)                 # HTML tags hatao
    text = text.replace("’", "'").replace("´", "'")      # curly apostrophe -> normal
    text = text.lower()
    # Prices: $12.99, rs 499, ₹1,299
    text = re.sub(r"(?:₹|rs\.?|inr|\$|£|€)\s?\d[\d,]*(?:\.\d+)?", " pricetok ", text)
    # Time jaise 09:59
    text = re.sub(r"\b\d{1,2}:\d{2}(?::\d{2})?\b", " timetok ", text)
    # Baaki numbers (2, 15%, 75)
    text = re.sub(r"\d+(?:[.,]\d+)?", " numtok ", text)
    # Extra symbols hatao, par ' ! ? rakho (negation aur urgency ke liye zaroori)
    text = re.sub(r"[^a-z'!?\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

if __name__ == "__main__":
    tests = [
        "Hurry! Only 2 left, offer ends in 09:59",
        "No thanks, I don’t like saving money",
        "Convenience fee ₹49 added",
    ]
    for t in tests:
        print(t, "\n  ->", clean_text(t))