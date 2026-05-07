from __future__ import annotations

import os
from datetime import datetime
from typing import Any

from alpaca.client import AlpacaNewsFetcher


class NewsService:
    def __init__(self, alpaca_api_key: str | None = None, alpaca_api_secret: str | None = None):
        self.alpaca_api_key = alpaca_api_key or os.getenv("API_KEY_ALPACA") or 'PKPL3XHEFLDL2APFHMREFBLULR'
        self.alpaca_api_secret = alpaca_api_secret or os.getenv("API_SECRET_ALPACA") or '3JK1TFapH9mRn3BVT2rGsnp3XpYiM9KrBU2KTPXw7cmV'
        print(self.alpaca_api_key, self.alpaca_api_secret)
        print(os.getenv("API_KEY_ALPACA"), os.getenv("API_SECRET_ALPACA"))
        if not self.alpaca_api_key or not self.alpaca_api_secret:
            raise ValueError(
                "Missing Alpaca credentials. Set API_KEY_ALPACA and API_SECRET_ALPACA."
            )
        self._fetcher = AlpacaNewsFetcher(self.alpaca_api_key, self.alpaca_api_secret)

    def fetch(self, ticker: str, start_date: str, end_date: str, max_articles: int) -> list[dict[str, Any]]:
        articles = self._fetcher.fetch_news(ticker, start_date, end_date)
        # Alpaca returns newest-first in practice, but do not rely on it.
        articles = sorted(articles, key=lambda a: a.get("timestamp") or "")
        return articles[-max_articles:]

    @staticmethod
    def normalize(article: dict[str, Any]) -> dict[str, Any]:
        ts = article.get("timestamp")
        if isinstance(ts, datetime):
            published_at = ts
        else:
            published_at = datetime.fromisoformat(str(ts))
        return {
            "published_at": published_at,
            "title": str(article.get("title") or ""),
            "summary": (str(article.get("summary")) if article.get("summary") is not None else None),
        }

