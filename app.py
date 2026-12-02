import os
import sys
from flask import Flask, request, jsonify, send_from_directory

BASE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(BASE, "src"))
from predict import predict, MODELS

app = Flask(__name__)

@app.get("/")
def home():
    return send_from_directory(os.path.join(BASE, "app"), "index.html")

@app.post("/predict")
def api():
    data = request.get_json(force=True, silent=True) or {}
    text = str(data.get("text", ""))[:1000]
    model = data.get("model", "Logistic Regression")
    if model not in MODELS:
        model = "Logistic Regression"
    return jsonify(predict(text, model))

if __name__ == "__main__":
    app.run(debug=True)
