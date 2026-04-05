from transformers import pipeline

# Tiny model (super small)
classifier = pipeline(
    "sentiment-analysis",
    model="sshleifer/tiny-distilbert-base-uncased-finetuned-sst-2-english"
)

def analyze_sentiment(text):
    if not text or not text.strip():
        return "Empty input", 0.0

    result = classifier(text)[0]

    label = result['label']
    score = result['score']

    if label == "POSITIVE":
        sentiment = "Positive 😊"
    else:
        sentiment = "Negative 😢"

    return sentiment, round(score, 3)


# Example usage
if __name__ == "__main__":
    text = input("Enter text: ")
    sentiment, confidence = analyze_sentiment(text)
    print(f"Sentiment: {sentiment}")
    print(f"Confidence: {confidence}")