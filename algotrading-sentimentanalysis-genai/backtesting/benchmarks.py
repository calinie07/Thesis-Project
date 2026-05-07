from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from backtesting.engine import BacktestConfig, EventDrivenBacktester
from backtesting.signal_types import SignalContext


def _always_buy(_: SignalContext) -> str:
    return "BUY"


def _always_hold(_: SignalContext) -> str:
    return "HOLD"


def random_signal_factory(seed: int = 42) -> Callable[[SignalContext], str]:
    rng = np.random.default_rng(seed)
    choices = np.array(["BUY", "HOLD", "SELL"], dtype=object)

    def _random_signal(_: SignalContext) -> str:
        return str(rng.choice(choices))

    return _random_signal


def buy_and_hold_equity_from_close(
    bars: pd.DataFrame,
    initial_cash: float = 100_000.0,
) -> pd.DataFrame:
    if bars.empty:
        return pd.DataFrame(columns=["date", "equity", "daily_return"])
    start_close = float(bars["close"].iloc[0])
    shares = 0.0 if start_close <= 0 else initial_cash / start_close
    eq = bars[["date", "close"]].copy()
    eq["equity"] = shares * eq["close"]
    eq["daily_return"] = eq["equity"].pct_change().fillna(0.0)
    return eq[["date", "equity", "daily_return"]]


def build_benchmark_reports(
    symbol_bars: pd.DataFrame,
    news: pd.DataFrame,
    spy_bars: pd.DataFrame,
    config: BacktestConfig,
) -> dict[str, dict[str, object]]:
    engine = EventDrivenBacktester(config=config)
    always_buy = engine.run("ALWAYS_BUY", symbol_bars, news, _always_buy)
    always_hold = engine.run("ALWAYS_HOLD", symbol_bars, news, _always_hold)
    random_sig = engine.run("RANDOM", symbol_bars, news, random_signal_factory(seed=config.random_seed))

    spy_eq = buy_and_hold_equity_from_close(spy_bars, initial_cash=config.initial_cash)
    spy_metrics = {}
    if not spy_eq.empty:
        total_ret = float(spy_eq["equity"].iloc[-1] / spy_eq["equity"].iloc[0] - 1.0)
        ann = float((1.0 + total_ret) ** (252 / max(len(spy_eq), 1)) - 1.0)
        vol = float(spy_eq["daily_return"].std(ddof=0))
        sharpe = float((spy_eq["daily_return"].mean() / vol) * np.sqrt(252)) if vol > 0 else 0.0
        dd = float((spy_eq["equity"] / spy_eq["equity"].cummax() - 1.0).min())
        spy_metrics = {
            "cumulative_return": total_ret,
            "annualized_return": ann,
            "sharpe_ratio": sharpe,
            "max_drawdown": dd,
            "win_rate": float("nan"),
        }

    return {
        "always_buy": always_buy,
        "always_hold": always_hold,
        "random": random_sig,
        "spy_buy_and_hold": {
            "symbol": "SPY",
            "equity_curve": spy_eq,
            "metrics": spy_metrics,
            "signal_log": pd.DataFrame(),
            "trades": pd.DataFrame(),
            "signal_future_returns": pd.DataFrame(),
        },
    }
