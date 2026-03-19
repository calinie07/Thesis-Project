from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from transformers import pipeline


class HFSentimentAnalysis:
    """
    Local HuggingFace sentiment scorer.

    Default model is finance-oriented (FinBERT). Override with HF_SENTIMENT_MODEL.
    """

    _instance: Optional["HFSentimentAnalysis"] = None

    def __new__(cls):
        if not cls._instance:
            cls._instance = super(HFSentimentAnalysis, cls).__new__(cls)
            cls._instance._init_pipeline()
        return cls._instance

    def _init_pipeline(self) -> None:
        model = os.getenv("HF_SENTIMENT_MODEL", "ProsusAI/finbert")
        try:
            self.classifier = pipeline("sentiment-analysis", model=model)
            self.model_name = model
        except Exception:
            # Fallback to whatever default pipeline is available
            self.classifier = pipeline("sentiment-analysis")
            self.model_name = "pipeline_default"

    @staticmethod
    def _label_map(label: str) -> str:
        l = (label or "").strip().lower()
        if l in ("positive", "pos", "bullish"):
            return "positive"
        if l in ("negative", "neg", "bearish"):
            return "negative"
        if l == "neutral":
            return "neutral"
        # Some models return LABEL_0/LABEL_1 (sst2). We treat unknown as neutral.
        return "neutral"

    def analyze_article(self, ticker: str, title: str, summary: Optional[str] = None) -> Dict[str, Any]:
        text = (title or "").strip()
        if summary:
            text = f"{text}\n\n{summary}".strip()

        out = self.classifier(text[:4000])
        first = out[0] if isinstance(out, list) and out else {}
        label = self._label_map(str(first.get("label", "neutral")))
        score = float(first.get("score", 0.0) or 0.0)

        # If model is binary and unsure, call it neutral
        if label in ("positive", "negative") and score < float(os.getenv("HF_NEUTRAL_THRESHOLD", "0.55")):
            label = "neutral"

        sentiment_score = 0.0
        if label == "positive":
            sentiment_score = min(1.0, max(0.0, score))
        elif label == "negative":
            sentiment_score = -min(1.0, max(0.0, score))

        topics: List[str] = []
        # Keep this simple (no extra model). Can be improved later.
        rationale = f"hf({self.model_name}) label={label} score={score:.3f}"

        return {
            "sentiment_label": label,
            "sentiment_score": sentiment_score,
            "confidence": min(1.0, max(0.0, score)),
            # HF model doesn't know ticker relevance/impact; set conservative defaults.
            "relevance": 0.5,
            "impact": 0.3,
            "topics": topics,
            "rationale": rationale,
            "source": "hf",
            "hf_raw": first,
        }

