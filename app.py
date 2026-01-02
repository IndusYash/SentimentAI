from flask import Flask, request, jsonify, send_file
from transformers import pipeline

app = Flask(__name__)

# Load AI model once
sentiment_ai = pipeline("sentiment-analysis", model="cardiffnlp/twitter-roberta-base-sentiment")

@app.route("/analyze", methods=["POST"])
def analyze_sentiment():
    data = request.get_json()
    text = data.get("text", "")

    if not text.strip():
        return jsonify({"error": "Text input is empty"}), 400

    result = sentiment_ai(text)[0]

    label_map = {
        "LABEL_0": "Negative",
        "LABEL_1": "Neutral",
        "LABEL_2": "Positive"
    }

    return jsonify({
        "text": text,
        "sentiment": label_map.get(result["label"], result["label"]),
        "confidence": round(result["score"], 4)
    })

@app.route("/")
def home():
    return send_file("index.html")

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
