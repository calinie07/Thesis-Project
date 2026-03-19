from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import requests
import streamlit as st
import yfinance as yf


BIG_FIRMS = [
    "AAPL",
    "MSFT",
    "NVDA",
    "AMZN",
    "GOOGL",
    "META",
    "TSLA",
    "JPM",
    "KO",
    "PEP",
]


def api_base_url() -> str:
    return os.getenv("SENTIMENT_API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")


def call_api(path: str, payload: Dict[str, Any]) -> Any:
    url = f"{api_base_url()}{path}"
    resp = requests.post(url, json=payload, timeout=120)
    if resp.status_code >= 400:
        raise RuntimeError(f"{resp.status_code} {resp.text}")
    return resp.json()


def fetch_price_history(ticker: str, days: int) -> pd.DataFrame:
    end = datetime.now(timezone.utc)
    start = end - timedelta(days=days)
    df = yf.download(ticker, start=start.date().isoformat(), end=end.date().isoformat())
    if df.empty:
        return df
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = ["_".join([str(x) for x in c if str(x)]) for c in df.columns]
    df = df.reset_index()
    if "Date" in df.columns:
        df = df.rename(columns={"Date": "date"})
    return df


def format_prob(p: float) -> str:
    try:
        return f"{float(p) * 100:.1f}%"
    except Exception:
        return "—"


def main() -> None:
    st.set_page_config(page_title="News Sentiment Dashboard", layout="wide")

    st.sidebar.title("Sentiment UI")
    st.sidebar.caption("Backend: FastAPI + OpenAI/HF sentiment")

    menu = st.sidebar.radio("Menu", ["Big Firms", "Hot / Cold"], index=0)

    st.sidebar.divider()
    selected = st.sidebar.selectbox("Ticker", BIG_FIRMS, index=BIG_FIRMS.index("AAPL"))

    lookback_days = st.sidebar.slider("Lookback window (days)", min_value=1, max_value=30, value=7)
    max_articles = st.sidebar.slider("Max articles", min_value=5, max_value=100, value=20, step=5)
    refresh_cache = st.sidebar.checkbox("Refresh cache (re-score)", value=False)

    st.sidebar.divider()
    st.sidebar.text_input("API base URL", value=api_base_url(), disabled=True)

    if menu == "Hot / Cold":
        st.header("Hot / Cold (by ticker)")
        st.write("Select a ticker in the sidebar to view hot/cold news drivers for the lookback window.")

    # Main content
    st.header(f"{selected} — sentiment + news + price")

    col1, col2, col3 = st.columns([2.2, 1.6, 1.6])

    with st.spinner("Fetching sentiment aggregate..."):
        try:
            agg = call_api(
                "/sentiment/aggregate",
                {
                    "ticker": selected,
                    "lookback_days": lookback_days,
                    "max_articles": max_articles,
                    "refresh_cache": refresh_cache,
                },
            )
        except Exception as e:
            st.error(f"Aggregate request failed: {e}")
            return

    with col1:
        st.subheader("Price (lookback)")
        price_days = max(lookback_days, 7)
        df = fetch_price_history(selected, price_days)
        if df.empty:
            st.warning("No price data.")
        else:
            # Prefer Close_* when yfinance flattened by ticker
            close_col = "Close"
            for c in df.columns:
                if c.startswith("Close"):
                    close_col = c
                    break
            chart_df = df[["date", close_col]].rename(columns={close_col: "close"}).set_index("date")
            st.line_chart(chart_df)

    with col2:
        st.subheader("Recommendation")
        buy = float(agg.get("buy_prob", 0.0) or 0.0)
        sell = float(agg.get("sell_prob", 0.0) or 0.0)
        hold = float(agg.get("hold_prob", 0.0) or 0.0)
        sentiment_index = agg.get("sentiment_index", 0.0)

        action = "HOLD"
        if buy >= sell and buy >= hold:
            action = "BUY"
        elif sell >= buy and sell >= hold:
            action = "SELL"

        st.metric("Action", action)
        st.metric("Sentiment index", f"{float(sentiment_index):.3f}")

        st.write("Probabilities")
        st.progress(min(1.0, max(0.0, buy)), text=f"BUY {format_prob(buy)}")
        st.progress(min(1.0, max(0.0, sell)), text=f"SELL {format_prob(sell)}")
        st.progress(min(1.0, max(0.0, hold)), text=f"HOLD {format_prob(hold)}")

        st.caption("Tip: if OpenAI quota is exceeded, the backend uses HF (FinBERT) fallback.")

    with col3:
        st.subheader("Hot / Cold drivers")
        hot = agg.get("hot_news", []) or []
        cold = agg.get("cold_news", []) or []

        st.write("Hot")
        if not hot:
            st.caption("No hot items.")
        else:
            for item in hot[:5]:
                st.markdown(f"- **{item.get('title','')}**  \n  score={item.get('sentiment_score')} conf={item.get('confidence')}")

        st.write("Cold")
        if not cold:
            st.caption("No cold items.")
        else:
            for item in cold[:5]:
                st.markdown(f"- **{item.get('title','')}**  \n  score={item.get('sentiment_score')} conf={item.get('confidence')}")

    st.divider()
    st.subheader("Latest news")

    with st.spinner("Fetching latest articles..."):
        try:
            articles = call_api(
                "/sentiment/articles",
                {
                    "ticker": selected,
                    "lookback_days": lookback_days,
                    "max_articles": max_articles,
                    "refresh_cache": refresh_cache,
                },
            )
        except Exception as e:
            st.error(f"Articles request failed: {e}")
            return

    if not articles:
        st.info("No articles found in this window.")
        return

    for a in reversed(articles[-20:]):  # show most recent near top
        published_at = a.get("published_at")
        label = a.get("sentiment_label")
        score = a.get("sentiment_score")
        conf = a.get("confidence")
        rationale = a.get("rationale")

        with st.expander(f"{published_at} — {label} (score={score}, conf={conf}) — {a.get('title','')}"):
            if a.get("summary"):
                st.write(a["summary"])
            if rationale:
                st.caption(rationale)
            raw = a.get("raw")
            if raw and st.checkbox("Show raw", key=f"raw_{a.get('id')}"):
                st.json(raw)


if __name__ == "__main__":
    main()

