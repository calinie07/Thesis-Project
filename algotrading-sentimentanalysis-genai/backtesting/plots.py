from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def plot_equity_curves(
    strategy_equity: pd.DataFrame,
    benchmark_equities: dict[str, pd.DataFrame],
    out_path: str | Path,
    title: str = "Equity Curve Comparison",
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    if not strategy_equity.empty:
        ax.plot(strategy_equity["date"], strategy_equity["equity"], label="News Strategy", linewidth=2.0)

    for name, eq in benchmark_equities.items():
        if eq is None or eq.empty:
            continue
        ax.plot(eq["date"], eq["equity"], label=name, alpha=0.9)

    ax.set_title(title)
    ax.set_xlabel("Date")
    ax.set_ylabel("Portfolio Value")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_drawdown(
    equity_curve: pd.DataFrame,
    out_path: str | Path,
    title: str = "Strategy Drawdown",
) -> None:
    if equity_curve.empty:
        return
    drawdown = equity_curve["equity"] / equity_curve["equity"].cummax() - 1.0
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.fill_between(equity_curve["date"], drawdown.values, 0.0, alpha=0.35)
    ax.plot(equity_curve["date"], drawdown.values, linewidth=1.0)
    ax.set_title(title)
    ax.set_ylabel("Drawdown")
    ax.set_xlabel("Date")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def plot_signal_distribution(signal_log: pd.DataFrame, out_path: str | Path) -> None:
    if signal_log.empty:
        return
    counts = signal_log["signal"].value_counts().reindex(["BUY", "HOLD", "SELL"]).fillna(0.0)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.bar(counts.index, counts.values)
    ax.set_title("Signal Distribution")
    ax.set_ylabel("Count")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
