from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import pandas as pd

SignalValue = Literal["BUY", "HOLD", "SELL"]


@dataclass(frozen=True)
class SignalContext:
    """Input passed to user-provided signal functions."""

    symbol: str
    signal_time: pd.Timestamp
    execution_time: pd.Timestamp
    history: pd.DataFrame
    current_bar: pd.Series
    news_slice: pd.DataFrame


SignalFunction = Callable[[SignalContext], SignalValue]
