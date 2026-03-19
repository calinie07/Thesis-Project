from __future__ import annotations

import math
import os
from typing import List, Optional, Tuple

from api.models import ArticleSentiment


def _softmax3(a: float, b: float, c: float) -> Tuple[float, float, float]:
    m = max(a, b, c)
    ea = math.exp(a - m)
    eb = math.exp(b - m)
    ec = math.exp(c - m)
    s = ea + eb + ec
    return ea / s, eb / s, ec / s


class SignalAggregator:
    """
    Aggregates per-article sentiment into a window-level signal + probabilities.
    """

    def __init__(self, k: Optional[float] = None):
        # k controls confidence: larger k -> more decisive buy/sell probabilities
        if k is None:
            try:
                k = float(os.getenv("SENTIMENT_PROB_K", "2.5"))
            except Exception:
                k = 2.5
        self.k = k

    @staticmethod
    def weighted_score(a: ArticleSentiment) -> float:
        w = float(a.confidence) * float(a.relevance) * float(a.impact)
        return float(a.sentiment_score) * w

    @staticmethod
    def weight(a: ArticleSentiment) -> float:
        return float(a.confidence) * float(a.relevance) * float(a.impact)

    def aggregate_index(self, articles: List[ArticleSentiment]) -> float:
        denom = sum(self.weight(a) for a in articles)
        if denom <= 0:
            return 0.0
        num = sum(self.weighted_score(a) for a in articles)
        # This stays in [-1,1] because sentiment_score is [-1,1] and we normalize by weights.
        return max(-1.0, min(1.0, num / denom))

    def probs(self, sentiment_index: float) -> Tuple[float, float, float]:
        # Simple mapping: buy responds to +index, sell to -index, hold is baseline.
        buy, sell, hold = _softmax3(self.k * sentiment_index, -self.k * sentiment_index, 0.0)
        return buy, sell, hold

    def hot_cold(
        self, articles: List[ArticleSentiment], k: int = 5
    ) -> Tuple[List[ArticleSentiment], List[ArticleSentiment]]:
        scored = [(self.weighted_score(a), a) for a in articles]
        hot = [a for s, a in sorted(scored, key=lambda x: x[0], reverse=True) if s > 0][:k]
        cold = [a for s, a in sorted(scored, key=lambda x: x[0]) if s < 0][:k]
        return hot, cold

