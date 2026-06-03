"""News sentiment analysis using VADER (fast) or FinBERT (accurate)."""
from __future__ import annotations

import math
from typing import Optional

from data.fetcher import NewsItem
from config.settings import Settings


class SentimentAnalyzer:
    def __init__(self, settings: Settings) -> None:
        self.s = settings
        self._vader = None
        self._finbert = None

    # ------------------------------------------------------------------
    def _load_vader(self):
        if self._vader is None:
            from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
            self._vader = SentimentIntensityAnalyzer()

    def _load_finbert(self):
        if self._finbert is None:
            from transformers import pipeline
            self._finbert = pipeline(
                "text-classification",
                model=self.s.finbert_model,
                cache_dir=self.s.finbert_cache_dir,
                device=-1,    # CPU
                truncation=True,
                max_length=512,
            )

    # ------------------------------------------------------------------
    def analyze_text(self, text: str) -> float:
        """Return score in [-1, +1]."""
        text = text.strip()
        if not text:
            return 0.0

        if self.s.sentiment_backend == "finbert":
            return self._finbert_score(text)
        return self._vader_score(text)

    def _vader_score(self, text: str) -> float:
        self._load_vader()
        scores = self._vader.polarity_scores(text)
        return float(scores["compound"])   # already in [-1, +1]

    def _finbert_score(self, text: str) -> float:
        try:
            self._load_finbert()
            result = self._finbert(text[:512])[0]
            label = result["label"].lower()
            score = float(result["score"])
            if label == "positive":
                return score
            elif label == "negative":
                return -score
            return 0.0
        except Exception:
            return self._vader_score(text)

    # ------------------------------------------------------------------
    def analyze_news(self, news_items: list[NewsItem]) -> list[NewsItem]:
        """Batch-score all news items, filling sentiment_score field."""
        for item in news_items:
            text = f"{item.title}. {item.summary}".strip()
            item.sentiment_score = self.analyze_text(text)
        return news_items

    def aggregate_sentiment(self, news_items: list[NewsItem]) -> float:
        """Exponentially-weighted average (recent news weighted higher)."""
        if not news_items:
            return 0.0
        scored = [n for n in news_items if n.sentiment_score is not None]
        if not scored:
            return 0.0
        scored_sorted = sorted(scored, key=lambda n: n.published_at, reverse=True)
        total_weight = 0.0
        weighted_sum = 0.0
        for i, item in enumerate(scored_sorted):
            w = math.exp(-0.3 * i)   # decay factor
            weighted_sum += (item.sentiment_score or 0.0) * w
            total_weight += w
        return weighted_sum / total_weight if total_weight else 0.0

    def get_label(self, score: float) -> str:
        if score >= 0.5:
            return "Very Bullish"
        elif score >= 0.15:
            return "Bullish"
        elif score <= -0.5:
            return "Very Bearish"
        elif score <= -0.15:
            return "Bearish"
        return "Neutral"
