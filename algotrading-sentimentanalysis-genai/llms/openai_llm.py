from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Literal, Optional

from openai import OpenAI


SentimentLabel = Literal["positive", "neutral", "negative"]


class OpenAISentimentAnalysis:
    """
    OpenAI-backed sentiment analysis.

    This module started as a simple label classifier and was refactored to return
    structured scores suitable for an API/frontend.
    """

    _instance: Optional["OpenAISentimentAnalysis"] = None

    def __new__(cls, api_key: str):
        if not cls._instance:
            cls._instance = super(OpenAISentimentAnalysis, cls).__new__(cls)
            cls._instance.client = OpenAI(api_key=api_key)
        return cls._instance

    @staticmethod
    def _clean_text(s: Optional[str]) -> str:
        if not s:
            return ""
        return " ".join(str(s).split())

    def analyze_sentiment(self, text: str) -> str:
        """
        Legacy helper: returns 'Positive'/'Negative'/'Neutral' as a string.
        """
        prompt = f"Classify the sentiment as Positive, Negative, or Neutral.\n\nText:\n{text}"
        response = self.client.completions.create(
            model=os.getenv("OPENAI_LEGACY_MODEL", "gpt-3.5-turbo-instruct"),
            prompt=prompt,
            max_tokens=6,
            temperature=0,
        )
        return (response.choices[0].text or "").strip()

    def analyze_article(
        self, ticker: str, title: str, summary: Optional[str] = None
    ) -> Dict[str, Any]:
        """
        Structured analysis for a single news article.

        Returns a dict with keys:
        - sentiment_label: 'positive'|'neutral'|'negative'
        - sentiment_score: float in [-1,1]
        - confidence, relevance, impact: floats in [0,1]
        - topics: list[str]
        - rationale: short string
        """
        # Prefer a widely-available default; override with OPENAI_MODEL.
        model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        system = (
            "You are a trading news sentiment analyst. "
            "Return ONLY valid JSON matching the requested schema. "
            "No markdown, no extra keys, no prose outside JSON."
        )
        user = (
            f"Ticker: {ticker}\n"
            f"Title: {self._clean_text(title)}\n"
            f"Summary: {self._clean_text(summary)}\n\n"
            "Task:\n"
            "1) Classify sentiment_label as one of: positive, neutral, negative.\n"
            "2) Provide sentiment_score in [-1, 1] where sign matches label and magnitude is strength.\n"
            "3) Provide confidence in [0,1] for your sentiment judgment.\n"
            "4) Provide relevance in [0,1] for how directly this news affects the ticker.\n"
            "5) Provide impact in [0,1] for expected market impact magnitude over the next few days.\n"
            "6) Provide topics as a short list of strings.\n"
            "7) Provide a 1-2 sentence rationale.\n\n"
            "Output JSON schema:\n"
            "{\n"
            '  "sentiment_label": "positive|neutral|negative",\n'
            '  "sentiment_score": -1.0,\n'
            '  "confidence": 0.0,\n'
            '  "relevance": 0.0,\n'
            '  "impact": 0.0,\n'
            '  "topics": ["topic1"],\n'
            '  "rationale": "string"\n'
            "}"
        )

        fallback: Dict[str, Any] = {
            "sentiment_label": "neutral",
            "sentiment_score": 0.0,
            "confidence": 0.0,
            "relevance": 0.0,
            "impact": 0.0,
            "topics": [],
            "rationale": None,
        }

        def _with_error(err: Exception, stage: str) -> Dict[str, Any]:
            if os.getenv("SENTIMENT_DEBUG", "").lower() in ("1", "true", "yes", "on"):
                out = dict(fallback)
                out["rationale"] = f"fallback({stage}): {type(err).__name__}: {err}"
                out["error"] = {"stage": stage, "type": type(err).__name__, "message": str(err)}
                return out
            return fallback

        def _extract_json_object(text: str) -> Dict[str, Any]:
            """
            Best-effort extraction of the first JSON object in a string.
            """
            text = text.strip()
            if text.startswith("{") and text.endswith("}"):
                return json.loads(text)
            m = re.search(r"\{[\s\S]*\}", text)
            if not m:
                raise ValueError("No JSON object found in model output")
            return json.loads(m.group(0))

        try:
            # Attempt 1: strict JSON response format (best when supported)
            resp = self.client.chat.completions.create(
                model=model,
                temperature=0,
                response_format={"type": "json_object"},
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": user},
                ],
            )
            content = (resp.choices[0].message.content or "").strip()
            data = json.loads(content)
        except Exception as e1:
            # Attempt 2: plain text response; extract JSON object from content
            try:
                resp = self.client.chat.completions.create(
                    model=model,
                    temperature=0,
                    messages=[
                        {"role": "system", "content": system},
                        {"role": "user", "content": user + "\n\nReturn ONLY JSON."},
                    ],
                )
                content = (resp.choices[0].message.content or "").strip()
                data = _extract_json_object(content)
            except Exception as e2:
                return _with_error(e2, stage="chat.completions")

        # Basic validation/coercion (keep minimal; API layer will enforce ranges too)
        label = str(data.get("sentiment_label", "neutral")).lower()
        if label not in ("positive", "neutral", "negative"):
            label = "neutral"
        data["sentiment_label"] = label

        for k, lo, hi in (
            ("sentiment_score", -1.0, 1.0),
            ("confidence", 0.0, 1.0),
            ("relevance", 0.0, 1.0),
            ("impact", 0.0, 1.0),
        ):
            try:
                v = float(data.get(k, 0.0))
            except Exception:
                v = 0.0
            data[k] = min(hi, max(lo, v))

        topics = data.get("topics", [])
        if not isinstance(topics, list):
            topics = []
        data["topics"] = [str(t) for t in topics][:10]
        data["rationale"] = (str(data.get("rationale")) if data.get("rationale") is not None else None)

        return data


if __name__ == "__main__":
    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    if not api_key:
        raise SystemExit("Set OPENAI_API_KEY (or legacy API_KEY) in the environment.")

    sa = OpenAISentimentAnalysis(api_key)
    out = sa.analyze_article(
        ticker="AAPL",
        title="Apple announces record services revenue and new subscription bundle",
        summary="The company reported strong services growth and introduced a new bundle for Apple One.",
    )
    print(json.dumps(out, indent=2))
