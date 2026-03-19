from __future__ import annotations

import hashlib
import os

from fastapi import APIRouter, HTTPException

from api.models import ArticleSentiment, SentimentWindowRequest, WindowAggregate
from api.services.aggregation_service import SignalAggregator
from api.services.news_service import NewsService
from api.services.sqlite_cache import SentimentSQLiteCache
from llms.hf_sentiment import HFSentimentAnalysis
from llms.openai_llm import OpenAISentimentAnalysis


router = APIRouter()


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/sentiment/articles", response_model=list[ArticleSentiment])
def sentiment_articles(req: SentimentWindowRequest) -> list[ArticleSentiment]:
    """
    Fetches news for the requested window and returns per-article sentiment.

    Note: sentiment scoring is implemented in the next steps. For now, this returns
    a neutral placeholder response so the contract is stable for a future frontend.
    """
    try:
        news = NewsService()
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))

    api_key = os.getenv("OPENAI_API_KEY") or os.getenv("API_KEY")
    sentiment = OpenAISentimentAnalysis(api_key) if api_key else None
    hf_sentiment = HFSentimentAnalysis()
    cache = SentimentSQLiteCache()

    start_date, end_date = req.to_alpaca_dates()
    raw_articles = news.fetch(req.ticker, start_date, end_date, max_articles=int(req.max_articles or 50))
    normalized = [news.normalize(a) for a in raw_articles]

    results: list[ArticleSentiment] = []
    for a in normalized:
        id_source = f"{req.ticker}:{a['published_at'].isoformat()}:{a['title']}".encode("utf-8")
        aid = hashlib.sha256(id_source).hexdigest()[:24]
        scored = None if req.refresh_cache else cache.get(req.ticker, aid)
        if scored is None:
            scored = None
            if sentiment is not None:
                scored = sentiment.analyze_article(
                    ticker=req.ticker,
                    title=a["title"],
                    summary=a["summary"],
                )

            # If OpenAI failed (e.g. quota/rate limit) it returns fallback (all zeros).
            if not scored or all(float(scored.get(k, 0.0)) == 0.0 for k in ("confidence", "relevance", "impact")):
                scored = hf_sentiment.analyze_article(
                    ticker=req.ticker,
                    title=a["title"],
                    summary=a["summary"],
                )

            # Avoid poisoning the cache with the all-zero fallback payload
            if any(
                float(scored.get(k, 0.0)) > 0.0
                for k in ("confidence", "relevance", "impact")
            ):
                cache.set(req.ticker, aid, scored)
        results.append(
            ArticleSentiment(
                id=aid,
                published_at=a["published_at"],
                title=a["title"],
                summary=a["summary"],
                sentiment_label=scored["sentiment_label"],
                sentiment_score=scored["sentiment_score"],
                confidence=scored["confidence"],
                relevance=scored["relevance"],
                impact=scored["impact"],
                topics=scored["topics"],
                rationale=scored.get("rationale"),
                raw=scored,
            )
        )

    return results


@router.post("/sentiment/aggregate", response_model=WindowAggregate)
def sentiment_aggregate(req: SentimentWindowRequest) -> WindowAggregate:
    """Returns buy/sell/hold probabilities + hot/cold news for a window."""
    articles = sentiment_articles(req)
    window_start, window_end = req.resolve_window()

    agg = SignalAggregator()
    idx = agg.aggregate_index(articles)
    buy, sell, hold = agg.probs(idx)
    hot, cold = agg.hot_cold(articles, k=5)

    return WindowAggregate(
        ticker=req.ticker,
        window_start=window_start,
        window_end=window_end,
        sentiment_index=idx,
        buy_prob=buy,
        sell_prob=sell,
        hold_prob=hold,
        hot_news=hot,
        cold_news=cold,
    )

