from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Literal, Optional, Tuple

from pydantic import BaseModel, Field


SentimentLabel = Literal["positive", "neutral", "negative"]


class SentimentWindowRequest(BaseModel):
    ticker: str = Field(min_length=1, description="Stock ticker symbol, e.g. AAPL")
    window_start: Optional[datetime] = Field(
        default=None, description="Start (inclusive) of the news window (UTC)."
    )
    window_end: Optional[datetime] = Field(
        default=None, description="End (inclusive) of the news window (UTC)."
    )
    lookback_days: Optional[int] = Field(
        default=7,
        ge=1,
        le=365,
        description="Used when window_start/window_end are not provided.",
    )
    max_articles: Optional[int] = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum number of articles to fetch/analyze.",
    )
    refresh_cache: Optional[bool] = Field(
        default=False,
        description="If true, bypasses cache and recomputes sentiment for the window.",
    )

    def resolve_window(self) -> Tuple[datetime, datetime]:
        now = datetime.now(timezone.utc)
        if self.window_start and self.window_end:
            return self.window_start, self.window_end
        lookback = timedelta(days=int(self.lookback_days or 7))
        return now - lookback, now

    def to_alpaca_dates(self) -> Tuple[str, str]:
        start_dt, end_dt = self.resolve_window()
        # Alpaca's get_news accepts YYYY-MM-DD strings in your current code.
        return start_dt.date().isoformat(), end_dt.date().isoformat()


class ArticleInput(BaseModel):
    published_at: datetime
    title: str
    summary: Optional[str] = None


class ArticleSentiment(BaseModel):
    id: str
    published_at: datetime
    title: str
    summary: Optional[str] = None

    sentiment_label: SentimentLabel
    sentiment_score: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    relevance: float = Field(ge=0.0, le=1.0)
    impact: float = Field(ge=0.0, le=1.0)
    topics: List[str] = Field(default_factory=list)
    rationale: Optional[str] = None

    raw: Optional[Dict[str, Any]] = Field(
        default=None, description="Optional raw model output for debugging."
    )


class WindowAggregate(BaseModel):
    ticker: str
    window_start: datetime
    window_end: datetime

    sentiment_index: float = Field(ge=-1.0, le=1.0)
    buy_prob: float = Field(ge=0.0, le=1.0)
    sell_prob: float = Field(ge=0.0, le=1.0)
    hold_prob: float = Field(ge=0.0, le=1.0)

    hot_news: List[ArticleSentiment] = Field(default_factory=list)
    cold_news: List[ArticleSentiment] = Field(default_factory=list)
