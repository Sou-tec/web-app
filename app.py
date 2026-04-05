from flask import Flask, request, jsonify
from flask_cors import CORS
from transformers import pipeline
import os

app = Flask(__name__)
CORS(app)


classifier = pipeline(
    "sentiment-analysis",
    model="sshleifer/tiny-distilbert-base-uncased-finetuned-sst-2-english"
)

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json(force=True)
        text = data.get("text", "").strip()

        if not text:
            return jsonify({
                "error": "Empty input"
            }), 400

        # Limit text length (safe)
        text = text[:512]

        result = classifier(text)[0]

        label = result['label']
        score = result['score']

        # ✅ Tiny model gives POSITIVE / NEGATIVE
        if label == "POSITIVE":
            sentiment = "Positive 😊"
        else:
            sentiment = "Negative 😢"

        return jsonify({
            "text": text,
            "sentiment": sentiment,
            "score": round(score, 3)
        })

    except Exception as e:
        return jsonify({
            "error": str(e)
        }), 500


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)