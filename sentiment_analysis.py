"""
Sentiment Analysis — scores text snippets and aggregates
multiple headlines into an overall market sentiment signal.
"""

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

_analyzer = SentimentIntensityAnalyzer()


def analyze_text(text: str) -> float:
    """
    Return the compound VADER sentiment score for *text*.
    Range: -1.0 (most negative) → +1.0 (most positive).
    """
    return _analyzer.polarity_scores(text)["compound"]


def classify_score(score: float) -> str:
    """Map a compound score to a human-readable label."""
    if score >= 0.35:
        return "Bullish"
    elif score <= -0.35:
        return "Bearish"
    else:
        return "Neutral"


def aggregate_sentiment(texts: list[str]) -> dict:
    """
    Score a list of text snippets (e.g. news headlines) and
    return an aggregate sentiment reading.

    Returns dict with keys: score, label, bullish_count, bearish_count, neutral_count
    """
    scores = [analyze_text(t) for t in texts]
    avg    = sum(scores) / len(scores) if scores else 0.0

    labels = [classify_score(s) for s in scores]
    return {
        "score":         round(avg, 4),
        "label":         classify_score(avg),
        "bullish_count": labels.count("Bullish"),
        "bearish_count": labels.count("Bearish"),
        "neutral_count": labels.count("Neutral"),
        "total":         len(labels),
    }


if __name__ == "__main__":
    headlines = [
        "Bitcoin price surges past $65,000 on ETF news",
        "Crypto market faces regulatory uncertainty",
        "BTC consolidates near all-time high",
    ]
    result = aggregate_sentiment(headlines)
    print(result)
