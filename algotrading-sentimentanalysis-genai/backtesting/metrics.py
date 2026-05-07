from __future__ import annotations

from typing import Iterable

import numpy as np
import pandas as pd


def compute_performance_metrics(
    equity_curve: pd.DataFrame,
    trades: pd.DataFrame,
    trading_days_per_year: int = 252,
) -> dict[str, float]:
    if equity_curve.empty:
        return {}

    returns = equity_curve["daily_return"].fillna(0.0)
    total_return = float(equity_curve["equity"].iloc[-1] / equity_curve["equity"].iloc[0] - 1.0)
    annualized_return = float((1.0 + total_return) ** (trading_days_per_year / max(len(equity_curve), 1)) - 1.0)

    vol = float(returns.std(ddof=0))
    sharpe = float((returns.mean() / vol) * np.sqrt(trading_days_per_year)) if vol > 0 else 0.0

    running_max = equity_curve["equity"].cummax()
    drawdowns = equity_curve["equity"] / running_max - 1.0
    max_drawdown = float(drawdowns.min())

    closed_trades = trades[trades["is_close_fill"] == True] if "is_close_fill" in trades.columns else trades.iloc[0:0]
    if closed_trades.empty or "realized_pnl" not in closed_trades.columns:
        win_rate = float("nan")
    else:
        win_rate = float((closed_trades["realized_pnl"] > 0).mean())

    return {
        "cumulative_return": total_return,
        "annualized_return": annualized_return,
        "sharpe_ratio": sharpe,
        "max_drawdown": max_drawdown,
        "win_rate": win_rate,
    }


def compute_signal_future_returns(
    signal_log: pd.DataFrame,
    bars: pd.DataFrame,
    horizons: Iterable[int] = (1, 5, 10),
) -> pd.DataFrame:
    """
    Compute average close-to-close future returns grouped by signal value.
    """
    if signal_log.empty:
        return pd.DataFrame(columns=["signal", "horizon_days", "avg_future_return", "observations"])

    bars = bars.sort_values("date").reset_index(drop=True).copy()
    idx_by_date = {d: i for i, d in enumerate(bars["date"])}

    rows: list[dict[str, object]] = []
    for _, sig in signal_log.iterrows():
        date = sig["signal_date"]
        signal = sig["signal"]
        if date not in idx_by_date:
            continue
        i = idx_by_date[date]
        for h in horizons:
            j = i + h
            if j >= len(bars):
                continue
            fwd_ret = float(bars.loc[j, "close"] / bars.loc[i, "close"] - 1.0)
            rows.append({"signal": signal, "horizon_days": int(h), "future_return": fwd_ret})

    if not rows:
        return pd.DataFrame(columns=["signal", "horizon_days", "avg_future_return", "observations"])

    out = pd.DataFrame(rows)
    grouped = out.groupby(["signal", "horizon_days"], as_index=False).agg(
        avg_future_return=("future_return", "mean"),
        observations=("future_return", "size"),
    )
    return grouped.sort_values(["signal", "horizon_days"]).reset_index(drop=True)
