from __future__ import annotations

from pathlib import Path
import sys
import os
from datetime import datetime, timedelta, timezone
from typing import Any

import pandas as pd
import requests
import yfinance as yf

# Allow running as a script: python backtesting/example_news_backtest.py
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.models import ArticleSentiment
from api.services.aggregation_service import SignalAggregator
from backtesting.benchmarks import build_benchmark_reports
from backtesting.engine import BacktestConfig, EventDrivenBacktester
from backtesting.plots import plot_drawdown, plot_equity_curves, plot_signal_distribution
from backtesting.signal_types import SignalContext


def download_daily_ohlc(symbol: str, start: str, end: str) -> pd.DataFrame:
    raw = yf.download(symbol, start=start, end=end, auto_adjust=False, progress=False)
    if raw.empty:
        raise ValueError(f"No price data for {symbol} in {start} -> {end}.")
    if isinstance(raw.columns, pd.MultiIndex):
        raw.columns = [c[0].lower() for c in raw.columns]
    else:
        raw.columns = [str(c).lower() for c in raw.columns]
    out = raw.reset_index().rename(columns={"Date": "date", "Datetime": "date"})
    out.columns = [str(c).lower() for c in out.columns]
    return out[["date", "open", "close"]].dropna().copy()


def load_news_csv(path: str | Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    if "published_at" not in df.columns:
        raise ValueError("News CSV must include published_at column.")
    required = {"title", "sentiment_score", "confidence", "relevance", "impact"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"News CSV missing columns: {sorted(missing)}")
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df["summary"] = df.get("summary")
    return df.dropna(subset=["published_at"]).copy()


def fetch_scored_news_from_api(
    symbol: str,
    start: str,
    end: str,
    api_base_url: str = "http://127.0.0.1:8000",
    window_days: int = 14,
    max_articles_per_window: int = 200,
) -> pd.DataFrame:
    """
    Build a historical scored-news dataset by querying /sentiment/articles in time windows.
    Assumes your FastAPI backend is already running.
    """
    base = api_base_url.rstrip("/")
    url = f"{base}/sentiment/articles"
    health_url = f"{base}/health"

    try:
        h = requests.get(health_url, timeout=10)
        if h.status_code >= 400:
            raise RuntimeError(f"health check failed: {h.status_code} {h.text}")
    except Exception as e:
        raise RuntimeError(
            "Cannot reach sentiment API. Start backend first, e.g. "
            "`./venv/bin/python -m uvicorn api.app:app --port 8000`, then retry. "
            f"URL checked: {health_url}. Original error: {e}"
        ) from e

    start_dt = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
    end_dt = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
    total_days = max((end_dt - start_dt).days + 1, 1)
    approx_windows = max((total_days + window_days - 1) // window_days, 1)

    all_rows: list[dict[str, Any]] = []
    cur = start_dt
    window_idx = 0
    while cur <= end_dt:
        window_idx += 1
        win_end = min(cur + timedelta(days=window_days - 1), end_dt)
        print(
            f"[info] Fetching window {window_idx}/{approx_windows}: "
            f"{cur.date()} -> {win_end.date()}"
        )
        payload = {
            "ticker": symbol,
            "window_start": cur.isoformat(),
            "window_end": win_end.isoformat(),
            "max_articles": int(max_articles_per_window),
            "refresh_cache": False,
        }
        try:
            resp = requests.post(url, json=payload, timeout=180)
        except requests.RequestException as e:
            raise RuntimeError(
                f"API request failed for window {cur.date()} -> {win_end.date()} at {url}: {e}"
            ) from e
        if resp.status_code >= 400:
            raise RuntimeError(f"API error for window {cur.date()} -> {win_end.date()}: {resp.status_code} {resp.text}")
        rows = resp.json()
        if isinstance(rows, list):
            all_rows.extend(rows)
            print(f"[info]   received {len(rows)} rows (total so far: {len(all_rows)})")
        cur = win_end + timedelta(days=1)

    if not all_rows:
        return pd.DataFrame(columns=["id", "published_at", "title", "summary", "sentiment_score", "confidence", "relevance", "impact"])

    df = pd.DataFrame(all_rows)
    keep_cols = ["id", "published_at", "title", "summary", "sentiment_score", "confidence", "relevance", "impact"]
    for c in keep_cols:
        if c not in df.columns:
            df[c] = None
    df = df[keep_cols].copy()
    df["published_at"] = pd.to_datetime(df["published_at"], utc=True, errors="coerce")
    df = df.dropna(subset=["published_at", "title"]).drop_duplicates(subset=["id", "published_at", "title"], keep="last")
    return df.sort_values("published_at").reset_index(drop=True)


def your_existing_recommendation_function(news_slice: pd.DataFrame) -> str:
    """
    Replace this body with your production recommender, but keep the contract:
    input: historical news up to signal time
    output: BUY | HOLD | SELL
    """
    if news_slice.empty:
        return "HOLD"

    aggregator = SignalAggregator()
    articles: list[ArticleSentiment] = []
    for i, r in news_slice.tail(50).iterrows():
        articles.append(
            ArticleSentiment(
                id=str(r.get("id", i)),
                published_at=r["published_at"].to_pydatetime(),
                title=str(r["title"]),
                summary=None if pd.isna(r.get("summary")) else str(r.get("summary")),
                sentiment_label="positive" if float(r["sentiment_score"]) > 0 else ("negative" if float(r["sentiment_score"]) < 0 else "neutral"),
                sentiment_score=float(r["sentiment_score"]),
                confidence=float(r["confidence"]),
                relevance=float(r["relevance"]),
                impact=float(r["impact"]),
                topics=[],
            )
        )
    idx = aggregator.aggregate_index(articles)
    buy, sell, hold = aggregator.probs(idx)
    if buy >= sell and buy >= hold:
        return "BUY"
    if sell >= buy and sell >= hold:
        return "SELL"
    return "HOLD"


def signal_adapter(context: SignalContext) -> str:
    # Strictly no-lookahead: context.news_slice only includes rows <= signal_time.
    return your_existing_recommendation_function(context.news_slice)


def metrics_to_frame(main_report: dict[str, Any], benchmarks: dict[str, dict[str, Any]]) -> pd.DataFrame:
    rows = [{"strategy": "news_strategy", **main_report["metrics"]}]
    for name, report in benchmarks.items():
        rows.append({"strategy": name, **report.get("metrics", {})})
    return pd.DataFrame(rows)


def run_example() -> None:
    symbol = "AAPL"
    # Default to quick smoke-test range. Set BACKTEST_FULL=1 for full period.
    full_backtest = os.getenv("BACKTEST_FULL", "0") == "1"
    if full_backtest:
        start = "2022-01-01"
        end = "2025-01-01"
    else:
        end_dt = datetime.now(timezone.utc).date()
        start_dt = end_dt - timedelta(days=30)
        start = start_dt.isoformat()
        end = end_dt.isoformat()
    news_csv = "data/aapl_news_scored.csv"  # prepared historical Alpaca news + sentiment
    api_base_url = os.getenv("SENTIMENT_API_BASE_URL", "http://127.0.0.1:8000")
    out_dir = Path("output/backtest")
    out_dir.mkdir(parents=True, exist_ok=True)

    bars = download_daily_ohlc(symbol, start, end)
    spy_bars = download_daily_ohlc("SPY", start, end)
    news_path = Path(news_csv)
    if news_path.exists():
        news = load_news_csv(news_path)
    else:
        print(f"[info] {news_csv} not found. Fetching historical scored news from API...")
        news = fetch_scored_news_from_api(
            symbol=symbol,
            start=start,
            end=end,
            api_base_url=api_base_url,
            window_days=(14 if full_backtest else 7),
            max_articles_per_window=(200 if full_backtest else 30),
        )
        news_path.parent.mkdir(parents=True, exist_ok=True)
        news.to_csv(news_path, index=False)
        print(f"[info] Saved generated news dataset to {news_path.resolve()} ({len(news)} rows)")

    config = BacktestConfig(
        initial_cash=100_000.0,
        cost_bps=10.0,
        fixed_cost_per_trade=1.0,
        allow_short=False,
        random_seed=42,
    )
    backtester = EventDrivenBacktester(config)
    report = backtester.run(symbol=symbol, bars=bars, news=news, signal_function=signal_adapter)
    benchmarks = build_benchmark_reports(symbol_bars=bars, news=news, spy_bars=spy_bars, config=config)

    report["signal_log"].to_csv(out_dir / "signal_log.csv", index=False)
    report["trades"].to_csv(out_dir / "trade_log.csv", index=False)
    report["equity_curve"].to_csv(out_dir / "equity_curve.csv", index=False)
    report["signal_future_returns"].to_csv(out_dir / "signal_future_returns.csv", index=False)
    metrics_df = metrics_to_frame(report, benchmarks)
    metrics_df.to_csv(out_dir / "metrics.csv", index=False)

    benchmark_curves = {k: v["equity_curve"] for k, v in benchmarks.items()}
    plot_equity_curves(report["equity_curve"], benchmark_curves, out_dir / "equity_curves.png")
    plot_drawdown(report["equity_curve"], out_dir / "drawdown.png")
    plot_signal_distribution(report["signal_log"], out_dir / "signal_distribution.png")

    print("\n=== METRICS ===")
    print(metrics_df.to_string(index=False))
    print("\nSaved outputs to:", out_dir.resolve())


if __name__ == "__main__":
    run_example()
