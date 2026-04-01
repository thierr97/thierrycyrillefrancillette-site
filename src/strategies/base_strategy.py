"""
Abstract base class for all trading strategies.
Every strategy receives a DataFrame of OHLCV data and returns a Signal.
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from typing import Optional

import pandas as pd


class SignalType(str, Enum):
    BUY = "BUY"
    SELL = "SELL"
    HOLD = "HOLD"


@dataclass
class Signal:
    """
    Trading signal emitted by a strategy.

    Attributes:
        signal_type: BUY | SELL | HOLD
        strength:    0.0 – 1.0 confidence score
        price:       Suggested entry price (None = market)
        stop_loss:   Suggested stop-loss price
        take_profit: Suggested take-profit price
        reason:      Human-readable explanation
        strategy:    Strategy name that generated this signal
    """
    signal_type: SignalType
    strength: float = 0.5
    price: Optional[float] = None
    stop_loss: Optional[float] = None
    take_profit: Optional[float] = None
    reason: str = ""
    strategy: str = ""

    @property
    def is_actionable(self) -> bool:
        return self.signal_type != SignalType.HOLD

    def __repr__(self) -> str:
        return (
            f"Signal({self.signal_type.value} | strength={self.strength:.2f} | "
            f"{self.strategy} | {self.reason})"
        )


class BaseStrategy(ABC):
    """
    All strategies must implement `generate_signal`.
    They may optionally override `name` and `required_candles`.
    """

    def __init__(self, params: dict | None = None):
        self.params = params or {}

    @property
    def name(self) -> str:
        return self.__class__.__name__

    @property
    def required_candles(self) -> int:
        """Minimum number of candles needed for this strategy."""
        return 50

    @abstractmethod
    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Signal:
        """
        Analyse the OHLCV DataFrame and return a Signal.

        Parameters:
            df:     DataFrame with columns: open, high, low, close, volume
                    Index: datetime (open_time)
            symbol: Trading pair symbol (e.g. 'BTCUSDT')
        """

    def validate_df(self, df: pd.DataFrame) -> bool:
        """Ensure the DataFrame has enough rows and required columns."""
        required_cols = {"open", "high", "low", "close", "volume"}
        if not required_cols.issubset(df.columns):
            return False
        return len(df) >= self.required_candles
