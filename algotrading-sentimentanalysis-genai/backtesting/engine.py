from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from backtesting.metrics import compute_performance_metrics, compute_signal_future_returns
from backtesting.signal_types import SignalContext, SignalFunction, SignalValue


@dataclass
class BacktestConfig:
    initial_cash: float = 100_000.0
    cost_bps: float = 10.0
    fixed_cost_per_trade: float = 0.0
    allow_short: bool = False
    random_seed: int = 42

    def target_weight(self, signal: SignalValue) -> float:
        if signal == "BUY":
            return 1.0
        if signal == "SELL":
            return -1.0 if self.allow_short else 0.0
        return 0.0


class EventDrivenBacktester:
    """
    Daily event-driven backtester:
    - signal generated at day t close
    - execution at day t+1 open
    """

    def __init__(self, config: Optional[BacktestConfig] = None):
        self.config = config or BacktestConfig()

    @staticmethod
    def _prepare_bars(bars: pd.DataFrame) -> pd.DataFrame:
        required = {"date", "open", "close"}
        lower_columns = {str(c).lower() for c in bars.columns}
        missing = required - lower_columns
        if missing:
            raise ValueError(f"bars is missing required columns: {sorted(missing)}")

        renamed = {c: c.lower() for c in bars.columns}
        out = bars.rename(columns=renamed).copy()
        out["date"] = pd.to_datetime(out["date"], utc=True).dt.tz_convert(None)
        out = out.sort_values("date").drop_duplicates(subset=["date"], keep="last")
        out = out[["date", "open", "close"]].dropna()
        return out.reset_index(drop=True)

    @staticmethod
    def _prepare_news(news: pd.DataFrame) -> pd.DataFrame:
        if news.empty:
            return pd.DataFrame(columns=["published_at"])
        if "published_at" not in news.columns:
            raise ValueError("news must contain a published_at column")
        out = news.copy()
        out["published_at"] = pd.to_datetime(out["published_at"], utc=True).dt.tz_convert(None)
        return out.sort_values("published_at").reset_index(drop=True)

    def run(
        self,
        symbol: str,
        bars: pd.DataFrame,
        news: pd.DataFrame,
        signal_function: SignalFunction,
    ) -> dict[str, object]:
        bars = self._prepare_bars(bars)
        news = self._prepare_news(news)

        if len(bars) < 2:
            raise ValueError("Need at least 2 rows of bars for t -> t+1 execution.")

        cash = float(self.config.initial_cash)
        shares = 0.0
        avg_cost = 0.0
        pending_signal: SignalValue = "HOLD"

        signal_rows: list[dict[str, object]] = []
        trade_rows: list[dict[str, object]] = []
        position_rows: list[dict[str, object]] = []

        for i in range(len(bars)):
            row = bars.iloc[i]
            date = pd.Timestamp(row["date"])
            open_px = float(row["open"])
            close_px = float(row["close"])

            if i > 0:
                target_w = self.config.target_weight(pending_signal)
                equity_open_pre = cash + shares * open_px
                target_shares = 0.0 if open_px <= 0 else (target_w * equity_open_pre / open_px)
                delta_shares = target_shares - shares

                if not np.isclose(delta_shares, 0.0):
                    notional = delta_shares * open_px
                    cost = abs(notional) * (self.config.cost_bps / 10_000.0) + self.config.fixed_cost_per_trade
                    cash -= notional + cost

                    realized = 0.0
                    is_close_fill = False
                    if shares > 0 and delta_shares < 0:
                        closed_qty = min(shares, abs(delta_shares))
                        realized = (open_px - avg_cost) * closed_qty - cost
                        is_close_fill = True
                    elif shares < 0 and delta_shares > 0:
                        closed_qty = min(abs(shares), delta_shares)
                        realized = (avg_cost - open_px) * closed_qty - cost
                        is_close_fill = True

                    new_shares = shares + delta_shares
                    if np.isclose(new_shares, 0.0):
                        avg_cost = 0.0
                    elif np.sign(new_shares) != np.sign(shares) and not np.isclose(shares, 0.0):
                        avg_cost = open_px
                    elif np.sign(delta_shares) == np.sign(shares) and not np.isclose(delta_shares, 0.0):
                        gross = abs(shares) * avg_cost + abs(delta_shares) * open_px
                        avg_cost = gross / (abs(shares) + abs(delta_shares))

                    shares = new_shares
                    trade_rows.append(
                        {
                            "execution_date": date,
                            "signal_used": pending_signal,
                            "price": open_px,
                            "quantity": float(delta_shares),
                            "notional": float(notional),
                            "cost": float(cost),
                            "cash_after": float(cash),
                            "shares_after": float(shares),
                            "target_weight": float(target_w),
                            "realized_pnl": float(realized),
                            "is_close_fill": bool(is_close_fill),
                        }
                    )

            equity_close = cash + shares * close_px
            prev_equity = position_rows[-1]["equity"] if position_rows else self.config.initial_cash
            daily_return = float(equity_close / prev_equity - 1.0) if prev_equity != 0 else 0.0
            position_rows.append(
                {
                    "date": date,
                    "close_price": close_px,
                    "shares": float(shares),
                    "cash": float(cash),
                    "position_value": float(shares * close_px),
                    "equity": float(equity_close),
                    "daily_return": float(daily_return),
                }
            )

            if i < len(bars) - 1:
                signal_time = date + pd.Timedelta(hours=16)
                exec_time = bars.iloc[i + 1]["date"] + pd.Timedelta(hours=9, minutes=30)
                available_news = news[news["published_at"] <= signal_time]
                context = SignalContext(
                    symbol=symbol,
                    signal_time=signal_time,
                    execution_time=pd.Timestamp(exec_time),
                    history=bars.iloc[: i + 1].copy(),
                    current_bar=row.copy(),
                    news_slice=available_news.copy(),
                )
                signal = signal_function(context)
                if signal not in ("BUY", "HOLD", "SELL"):
                    raise ValueError(f"Invalid signal {signal!r}. Use BUY/HOLD/SELL.")
                pending_signal = signal
                signal_rows.append(
                    {
                        "signal_date": date,
                        "signal_time": signal_time,
                        "execution_date": bars.iloc[i + 1]["date"],
                        "signal": signal,
                        "news_count": int(len(available_news)),
                    }
                )

        signal_log = pd.DataFrame(signal_rows)
        trades = pd.DataFrame(
            trade_rows,
            columns=[
                "execution_date",
                "signal_used",
                "price",
                "quantity",
                "notional",
                "cost",
                "cash_after",
                "shares_after",
                "target_weight",
                "realized_pnl",
                "is_close_fill",
            ],
        )
        equity_curve = pd.DataFrame(position_rows)
        metrics = compute_performance_metrics(equity_curve=equity_curve, trades=trades)
        signal_forward = compute_signal_future_returns(signal_log=signal_log, bars=bars)

        return {
            "symbol": symbol,
            "bars": bars,
            "signal_log": signal_log,
            "trades": trades,
            "equity_curve": equity_curve,
            "metrics": metrics,
            "signal_future_returns": signal_forward,
        }
