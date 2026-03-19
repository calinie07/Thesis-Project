from __future__ import annotations

import json
import os
import sqlite3
import time
from typing import Any, Dict, Optional


class SentimentSQLiteCache:
    def __init__(self, db_path: Optional[str] = None, ttl_seconds: Optional[int] = None):
        self.db_path = db_path or os.getenv("SENTIMENT_CACHE_DB", "data/sentiment_cache.db")
        try:
            self.ttl_seconds = int(ttl_seconds or os.getenv("SENTIMENT_CACHE_TTL_SECONDS", "604800"))
        except Exception:
            self.ttl_seconds = 604800  # 7 days

        parent = os.path.dirname(self.db_path)
        if parent:
            os.makedirs(parent, exist_ok=True)

        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.db_path)

    def _init_db(self) -> None:
        with self._connect() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS sentiment_cache (
                    ticker TEXT NOT NULL,
                    article_id TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    updated_at INTEGER NOT NULL,
                    PRIMARY KEY (ticker, article_id)
                )
                """
            )
            con.execute(
                "CREATE INDEX IF NOT EXISTS idx_sentiment_updated_at ON sentiment_cache(updated_at)"
            )
            con.commit()

    def get(self, ticker: str, article_id: str) -> Optional[Dict[str, Any]]:
        now = int(time.time())
        with self._connect() as con:
            row = con.execute(
                "SELECT payload_json, updated_at FROM sentiment_cache WHERE ticker=? AND article_id=?",
                (ticker, article_id),
            ).fetchone()
            if not row:
                return None
            payload_json, updated_at = row
            if self.ttl_seconds and (now - int(updated_at)) > self.ttl_seconds:
                return None
            try:
                return json.loads(payload_json)
            except Exception:
                return None

    def set(self, ticker: str, article_id: str, payload: Dict[str, Any]) -> None:
        now = int(time.time())
        payload_json = json.dumps(payload, ensure_ascii=False)
        with self._connect() as con:
            con.execute(
                """
                INSERT INTO sentiment_cache (ticker, article_id, payload_json, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(ticker, article_id) DO UPDATE SET
                    payload_json=excluded.payload_json,
                    updated_at=excluded.updated_at
                """,
                (ticker, article_id, payload_json, now),
            )
            con.commit()

