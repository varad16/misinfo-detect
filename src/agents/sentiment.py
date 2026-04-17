"""Sentiment agent — BERT in real mode, lexicon heuristic in mock mode."""
from src.schemas import SentimentOutput


POSITIVE_WORDS = {"good", "great", "excellent", "true", "correct", "safe", "proven", "effective"}
NEGATIVE_WORDS = {"bad", "false", "wrong", "dangerous", "toxic", "harmful", "fake", "hoax", "bleach"}


class SentimentAgent:
    def __init__(self, mock_mode: bool = True):
        self.mock_mode = mock_mode
        self.pipeline = None
        if not mock_mode:
            import os
            from transformers import pipeline
            self.pipeline = pipeline(
                "sentiment-analysis",
                model=os.getenv("SENTIMENT_MODEL", "distilbert-base-uncased-finetuned-sst-2-english"),
            )

    def analyze(self, text: str) -> SentimentOutput:
        if self.mock_mode:
            words = set(text.lower().split())
            pos = len(words & POSITIVE_WORDS)
            neg = len(words & NEGATIVE_WORDS)
            if neg > pos:
                return SentimentOutput(label="negative", score=min(0.5 + 0.15 * neg, 0.99))
            if pos > neg:
                return SentimentOutput(label="positive", score=min(0.5 + 0.15 * pos, 0.99))
            return SentimentOutput(label="neutral", score=0.5)

        result = self.pipeline(text)[0]
        label = "positive" if result["label"].upper() == "POSITIVE" else "negative"
        return SentimentOutput(label=label, score=float(result["score"]))
