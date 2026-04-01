"""
RSI Strategy with divergence detection and dynamic thresholds.

Buy signals:
  - RSI crosses above oversold threshold (30)
  - Bullish divergence detected (price lower low, RSI higher low)

Sell signals:
  - RSI crosses below overbought threshold (70)
  - Bearish divergence detected
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import ta

from src.strategies.base_strategy import BaseStrategy, Signal, SignalType
from src.utils.logger import get_logger

logger = get_logger("RSIStrategy")


class RSIStrategy(BaseStrategy):

    DEFAULT_PARAMS = {
        "period": 14,
        "overbought": 70,
        "oversold": 30,
        "extreme_overbought": 80,
        "extreme_oversold": 20,
        "divergence_lookback": 5,
    }

    def __init__(self, params: dict | None = None):
        super().__init__({**self.DEFAULT_PARAMS, **(params or {})})

    @property
    def name(self) -> str:
        return "RSI"

    @property
    def required_candles(self) -> int:
        return self.params["period"] * 3

    def generate_signal(self, df: pd.DataFrame, symbol: str) -> Signal:
        if not self.validate_df(df):
            return Signal(SignalType.HOLD, reason="Insufficient data", strategy=self.name)

        df = df.copy()
        df["rsi"] = ta.momentum.RSIIndicator(df["close"], window=self.params["period"]).rsi()
        df.dropna(inplace=True)

        if len(df) < 3:
            return Signal(SignalType.HOLD, reason="Not enough RSI values", strategy=self.name)

        rsi_now = df["rsi"].iloc[-1]
        rsi_prev = df["rsi"].iloc[-2]
        price_now = df["close"].iloc[-1]
        overbought = self.params["overbought"]
        oversold = self.params["oversold"]

        # ── Extreme zones ──────────────────────────────────────────────────────
        if rsi_now <= self.params["extreme_oversold"]:
            return Signal(
                SignalType.BUY,
                strength=0.90,
                price=price_now,
                reason=f"RSI extreme oversold ({rsi_now:.1f})",
                strategy=self.name,
            )
        if rsi_now >= self.params["extreme_overbought"]:
            return Signal(
                SignalType.SELL,
                strength=0.90,
                price=price_now,
                reason=f"RSI extreme overbought ({rsi_now:.1f})",
                strategy=self.name,
            )

        # ── Crossover signals ──────────────────────────────────────────────────
        if rsi_prev <= oversold and rsi_now > oversold:
            strength = min(0.85, 0.5 + (oversold - rsi_prev) / oversold)
            divergence = self._detect_bullish_divergence(df)
            if divergence:
                strength = min(0.95, strength + 0.1)
            return Signal(
                SignalType.BUY,
                strength=strength,
                price=price_now,
                reason=f"RSI crossed oversold ({rsi_prev:.1f}→{rsi_now:.1f})"
                       + (" + bullish divergence" if divergence else ""),
                strategy=self.name,
            )

        if rsi_prev >= overbought and rsi_now < overbought:
            strength = min(0.85, 0.5 + (rsi_prev - overbought) / (100 - overbought))
            divergence = self._detect_bearish_divergence(df)
            if divergence:
                strength = min(0.95, strength + 0.1)
            return Signal(
                SignalType.SELL,
                strength=strength,
                price=price_now,
                reason=f"RSI crossed overbought ({rsi_prev:.1f}→{rsi_now:.1f})"
                       + (" + bearish divergence" if divergence else ""),
                strategy=self.name,
            )

        # ── Momentum score (weak signal) ───────────────────────────────────────
        if rsi_now < oversold:
            strength = 0.3 + (oversold - rsi_now) / oversold * 0.2
            return Signal(SignalType.BUY, strength=strength,
                          reason=f"RSI in oversold zone ({rsi_now:.1f})", strategy=self.name)

        if rsi_now > overbought:
            strength = 0.3 + (rsi_now - overbought) / (100 - overbought) * 0.2
            return Signal(SignalType.SELL, strength=strength,
                          reason=f"RSI in overbought zone ({rsi_now:.1f})", strategy=self.name)

        return Signal(SignalType.HOLD, reason=f"RSI neutral ({rsi_now:.1f})", strategy=self.name)

    def _detect_bullish_divergence(self, df: pd.DataFrame) -> bool:
        """Price makes lower low, RSI makes higher low."""
        lookback = self.params["divergence_lookback"]
        if len(df) < lookback + 1:
            return False
        window = df.tail(lookback + 1)
        price_lower_low = window["close"].iloc[-1] < window["close"].iloc[:-1].min()
        rsi_higher_low = window["rsi"].iloc[-1] > window["rsi"].iloc[:-1].min()
        return price_lower_low and rsi_higher_low

    def _detect_bearish_divergence(self, df: pd.DataFrame) -> bool:
        """Price makes higher high, RSI makes lower high."""
        lookback = self.params["divergence_lookback"]
        if len(df) < lookback + 1:
            return False
        window = df.tail(lookback + 1)
        price_higher_high = window["close"].iloc[-1] > window["close"].iloc[:-1].max()
        rsi_lower_high = window["rsi"].iloc[-1] < window["rsi"].iloc[:-1].max()
        return price_higher_high and rsi_lower_high
